//! Sākṣin — Direct witness of process death on Android/Termux
//!
//! A minimal process supervisor that records verifiable conditions
//! when supervised processes die. No inference. No prediction.
//! Just observable data.

use std::fs;
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::process::{Command, ExitStatus};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Local};
use clap::{Parser, Subcommand};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use signal_hook::consts::{SIGINT, SIGTERM};

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

/// A point-in-time snapshot of observable system conditions.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Snapshot {
    timestamp: String,
    mem_available_kb: Option<u64>,
    mem_total_kb: Option<u64>,
    self_oom_score: Option<i32>,
    self_oom_score_adj: Option<i32>,
    child_oom_score: Option<i32>,
    child_oom_score_adj: Option<i32>,
    kswapd_pgscan: Option<u64>,
}

impl Snapshot {
    fn empty() -> Self {
        Snapshot {
            timestamp: String::new(),
            mem_available_kb: None,
            mem_total_kb: None,
            self_oom_score: None,
            self_oom_score_adj: None,
            child_oom_score: None,
            child_oom_score_adj: None,
            kswapd_pgscan: None,
        }
    }
}

/// A verifiable record of a process death event.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct DeathRecord {
    pid: u32,
    command: String,
    died_at: String,
    signal: Option<i32>,
    exit_code: Option<i32>,
    uptime_secs: u64,
    restart_count: u32,
    snapshot_at_death: Snapshot,
    snapshot_before: Snapshot,
    before_secs_before_death: Option<f64>,
}

/// Restart policy for supervised processes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RestartPolicy {
    Never,
    OnFailure,
    Smart,
}

impl RestartPolicy {
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "never" => Ok(RestartPolicy::Never),
            "on-failure" => Ok(RestartPolicy::OnFailure),
            "smart" => Ok(RestartPolicy::Smart),
            _ => bail!("unknown restart policy: {}", s),
        }
    }
}

/// Shared state between the main loop and the snapshot taker thread.
struct SharedState {
    last_snapshot: Mutex<Snapshot>,
    child_pid: AtomicI32,
    termination_signal_received: Arc<AtomicBool>,
}

// ---------------------------------------------------------------------------
// /proc readers — all direct, no inference
// ---------------------------------------------------------------------------

fn read_meminfo() -> (Option<u64>, Option<u64>) {
    let content = match fs::read_to_string("/proc/meminfo") {
        Ok(c) => c,
        Err(_) => return (None, None),
    };
    let mut mem_available: Option<u64> = None;
    let mut mem_total: Option<u64> = None;
    for line in content.lines() {
        if line.starts_with("MemAvailable:") {
            mem_available = parse_kb_value(line);
        } else if line.starts_with("MemTotal:") {
            mem_total = parse_kb_value(line);
        }
    }
    (mem_available, mem_total)
}

fn parse_kb_value(line: &str) -> Option<u64> {
    line.split_whitespace()
        .nth(1)
        .and_then(|v| v.parse().ok())
}

fn read_oom_score(pid: i32) -> Option<i32> {
    let path = format!("/proc/{}/oom_score", pid);
    fs::read_to_string(&path)
        .ok()
        .and_then(|s| s.trim().parse().ok())
}

fn read_oom_score_adj(pid: i32) -> Option<i32> {
    let path = format!("/proc/{}/oom_score_adj", pid);
    let content = fs::read_to_string(&path).ok()?;
    content
        .split_whitespace()
        .next()
        .and_then(|v| v.parse().ok())
}

fn read_kswapd_pgscan() -> Option<u64> {
    let content = fs::read_to_string("/proc/vmstat").ok()?;
    for line in content.lines() {
        // There are pgscan_kswapd_anon and pgscan_kswapd_file in newer kernels,
        // and pgscan_kswapd in older ones. Use the first match.
        if line.starts_with("pgscan_kswapd") {
            return line.split_whitespace().nth(1).and_then(|v| v.parse().ok());
        }
    }
    None
}

fn take_snapshot(child_pid: i32) -> Snapshot {
    let (mem_available_kb, mem_total_kb) = read_meminfo();
    let self_pid: i32 = std::process::id() as i32;
    Snapshot {
        timestamp: Local::now().to_rfc3339(),
        mem_available_kb,
        mem_total_kb,
        self_oom_score: read_oom_score(self_pid),
        self_oom_score_adj: read_oom_score_adj(self_pid),
        child_oom_score: if child_pid > 0 {
            read_oom_score(child_pid)
        } else {
            None
        },
        child_oom_score_adj: if child_pid > 0 {
            read_oom_score_adj(child_pid)
        } else {
            None
        },
        kswapd_pgscan: read_kswapd_pgscan(),
    }
}

// ---------------------------------------------------------------------------
// SQLite persistence
// ---------------------------------------------------------------------------

fn db_path() -> PathBuf {
    let base = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    let dir = PathBuf::from(base).join(".sakshin");
    let _ = fs::create_dir_all(&dir);
    dir.join("deaths.db")
}

fn init_db(db: &Connection) -> Result<()> {
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS death_records (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            pid             INTEGER NOT NULL,
            command         TEXT NOT NULL,
            died_at         TEXT NOT NULL,
            signal          INTEGER,
            exit_code       INTEGER,
            uptime_secs     INTEGER NOT NULL,
            restart_count   INTEGER NOT NULL,
            death_mem_available_kb   INTEGER,
            death_mem_total_kb      INTEGER,
            death_self_oom_score    INTEGER,
            death_self_oom_adj      INTEGER,
            death_child_oom_score   INTEGER,
            death_child_oom_adj     INTEGER,
            death_kswapd_pgscan     INTEGER,
            death_snapshot_ts       TEXT,
            before_mem_available_kb INTEGER,
            before_mem_total_kb     INTEGER,
            before_self_oom_score   INTEGER,
            before_self_oom_adj     INTEGER,
            before_child_oom_score  INTEGER,
            before_child_oom_adj    INTEGER,
            before_kswapd_pgscan    INTEGER,
            before_snapshot_ts      TEXT,
            before_secs_before_death REAL,
            json_payload    TEXT
        );",
    )
    .context("failed to create death_records table")?;
    Ok(())
}

fn record_death(db: &Connection, rec: &DeathRecord) -> Result<()> {
    let ds = &rec.snapshot_at_death;
    let bs = &rec.snapshot_before;
    let json = serde_json::to_string(rec)?;

    db.execute(
        "INSERT INTO death_records (
            pid, command, died_at, signal, exit_code, uptime_secs, restart_count,
            death_mem_available_kb, death_mem_total_kb,
            death_self_oom_score, death_self_oom_adj,
            death_child_oom_score, death_child_oom_adj,
            death_kswapd_pgscan, death_snapshot_ts,
            before_mem_available_kb, before_mem_total_kb,
            before_self_oom_score, before_self_oom_adj,
            before_child_oom_score, before_child_oom_adj,
            before_kswapd_pgscan, before_snapshot_ts,
            before_secs_before_death, json_payload
        ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,
                  ?16,?17,?18,?19,?20,?21,?22,?23,?24,?25)",
        rusqlite::params![
            rec.pid,
            rec.command,
            rec.died_at,
            rec.signal,
            rec.exit_code,
            rec.uptime_secs,
            rec.restart_count,
            ds.mem_available_kb,
            ds.mem_total_kb,
            ds.self_oom_score,
            ds.self_oom_score_adj,
            ds.child_oom_score,
            ds.child_oom_score_adj,
            ds.kswapd_pgscan,
            ds.timestamp,
            bs.mem_available_kb,
            bs.mem_total_kb,
            bs.self_oom_score,
            bs.self_oom_score_adj,
            bs.child_oom_score,
            bs.child_oom_score_adj,
            bs.kswapd_pgscan,
            bs.timestamp,
            rec.before_secs_before_death,
            json,
        ],
    )
    .context("failed to insert death record")?;
    Ok(())
}

fn list_deaths(db: &Connection, limit: usize) -> Result<Vec<DeathRecord>> {
    let mut stmt = db.prepare(
        "SELECT json_payload FROM death_records ORDER BY id DESC LIMIT ?1",
    )?;
    let rows = stmt.query_map(rusqlite::params![limit as i64], |row| {
        let json: String = row.get(0)?;
        Ok(json)
    })?;

    let mut records = Vec::new();
    for row in rows {
        let json = row.context("failed to read row")?;
        if let Ok(rec) = serde_json::from_str::<DeathRecord>(&json) {
            records.push(rec);
        }
    }
    Ok(records)
}

// ---------------------------------------------------------------------------
// Snapshot taker thread
// ---------------------------------------------------------------------------

fn start_snapshot_taker(
    state: Arc<SharedState>,
    interval: Duration,
    running: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        while running.load(Ordering::Relaxed) {
            let child_pid = state.child_pid.load(Ordering::Relaxed);
            let snapshot = take_snapshot(child_pid);
            if let Ok(mut guard) = state.last_snapshot.lock() {
                *guard = snapshot;
            }
            thread::sleep(interval);
        }
    })
}

// ---------------------------------------------------------------------------
// Signal handler
// ---------------------------------------------------------------------------

fn install_signal_handlers(flag: Arc<AtomicBool>) -> Result<()> {
    signal_hook::flag::register(SIGTERM, Arc::clone(&flag))?;
    signal_hook::flag::register(SIGINT, Arc::clone(&flag))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Process runner
// ---------------------------------------------------------------------------

fn run_process_once(
    cmd: &[String],
    state: &Arc<SharedState>,
) -> Result<(u32, ExitStatus)> {
    let mut child = Command::new(&cmd[0])
        .args(&cmd[1..])
        .spawn()
        .with_context(|| format!("failed to spawn: {}", cmd[0]))?;

    let child_pid = child.id();
    state.child_pid.store(child_pid as i32, Ordering::Relaxed);
    eprintln!("[sakshin] spawned PID {} : {}", child_pid, cmd.join(" "));

    // Wait for the child, checking for termination signals
    loop {
        // Check if we received SIGTERM/SIGINT — forward to child
        if state.termination_signal_received.load(Ordering::Relaxed) {
            eprintln!(
                "[sakshin] received termination signal, forwarding SIGTERM to PID {}",
                child_pid
            );
            // Send SIGTERM first (graceful)
            unsafe {
                libc::kill(child_pid as i32, libc::SIGTERM);
            }
            // Give the child a grace period
            let grace_start = Instant::now();
            loop {
                match child.try_wait() {
                    Ok(Some(status)) => return Ok((child_pid, status)),
                    Ok(None) => {
                        if grace_start.elapsed() > Duration::from_secs(5) {
                            eprintln!(
                                "[sakshin] grace period expired, sending SIGKILL to PID {}",
                                child_pid
                            );
                            let _ = child.kill();
                            match child.wait() {
                                Ok(status) => return Ok((child_pid, status)),
                                Err(_) => {
                                    return Ok((child_pid, ExitStatus::from_raw(9 << 8)));
                                }
                            }
                        }
                        thread::sleep(Duration::from_millis(100));
                    }
                    Err(e) => {
                        eprintln!("[sakshin] error waiting for child: {}", e);
                        return Ok((child_pid, ExitStatus::from_raw(1 << 8)));
                    }
                }
            }
        }

        // Normal wait with polling
        match child.try_wait() {
            Ok(Some(status)) => return Ok((child_pid, status)),
            Ok(None) => thread::sleep(Duration::from_millis(200)),
            Err(e) => {
                eprintln!("[sakshin] error checking child status: {}", e);
                return Ok((child_pid, ExitStatus::from_raw(1 << 8)));
            }
        }
    }
}

/// Extract signal number from ExitStatus on Unix.
fn extract_signal(status: &ExitStatus) -> Option<i32> {
    use std::os::unix::process::ExitStatusExt;
    status.signal()
}

// ---------------------------------------------------------------------------
// Main run loop
// ---------------------------------------------------------------------------

fn run_supervisor(
    cmd: &[String],
    policy: RestartPolicy,
    max_restarts: u32,
    snapshot_interval_secs: u64,
) -> Result<()> {
    let db = Connection::open(db_path())?;
    init_db(&db)?;

    let termination_flag = Arc::new(AtomicBool::new(false));
    install_signal_handlers(Arc::clone(&termination_flag))?;

    let state = Arc::new(SharedState {
        last_snapshot: Mutex::new(Snapshot::empty()),
        child_pid: AtomicI32::new(0),
        termination_signal_received: Arc::clone(&termination_flag),
    });

    let running = Arc::new(AtomicBool::new(true));
    let snapshot_handle = start_snapshot_taker(
        Arc::clone(&state),
        Duration::from_secs(snapshot_interval_secs),
        Arc::clone(&running),
    );

    let mut restart_count: u32 = 0;

    loop {
        if termination_flag.load(Ordering::Relaxed) {
            eprintln!("[sakshin] shutdown requested, not restarting");
            break;
        }

        if restart_count >= max_restarts {
            eprintln!("[sakshin] reached max restarts ({})", max_restarts);
            break;
        }

        let start = Instant::now();
        let (child_pid, status) = run_process_once(cmd, &state)?;
        let uptime = start.elapsed();

        // Take death snapshot immediately — child already dead
        let snapshot_at_death = take_snapshot(0);

        // Get the last known snapshot before death
        let snapshot_before = state
            .last_snapshot
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| Snapshot::empty());

        // Calculate how old the before-snapshot is
        let before_secs = snapshot_before
            .timestamp
            .parse::<DateTime<Local>>()
            .ok()
            .map(|bt| {
                let now = Local::now();
                let diff = now.timestamp_millis() - bt.timestamp_millis();
                diff as f64 / 1000.0
            });

        let signal = extract_signal(&status);
        let exit_code = status.code();

        let record = DeathRecord {
            pid: child_pid,
            command: cmd.join(" "),
            died_at: Local::now().to_rfc3339(),
            signal,
            exit_code,
            uptime_secs: uptime.as_secs(),
            restart_count,
            snapshot_at_death,
            snapshot_before,
            before_secs_before_death: before_secs,
        };

        // Write to SQLite immediately — we might be killed next
        if let Err(e) = record_death(&db, &record) {
            eprintln!("[sakshin] failed to record death: {}", e);
        }

        // Print death summary to stderr
        eprintln!("[sakshin] process died: {}", record.died_at);
        eprintln!(
            "  signal: {}",
            signal
                .map(|s| format!("{} ({})", s, signal_name(s)))
                .unwrap_or_else(|| "n/a (normal exit)".to_string())
        );
        eprintln!(
            "  exit_code: {}",
            exit_code
                .map(|c| c.to_string())
                .unwrap_or_else(|| "n/a (killed by signal)".to_string())
        );
        eprintln!("  uptime: {}s", uptime.as_secs());
        eprintln!(
            "  MemAvailable at death: {}",
            record
                .snapshot_at_death
                .mem_available_kb
                .map(|v| format!("{} kB", v))
                .unwrap_or_else(|| "n/a".to_string())
        );
        eprintln!(
            "  self oom_score at death: {}",
            record
                .snapshot_at_death
                .self_oom_score
                .map(|v| v.to_string())
                .unwrap_or_else(|| "n/a".to_string())
        );
        eprintln!(
            "  MemAvailable before: {}",
            record
                .snapshot_before
                .mem_available_kb
                .map(|v| format!("{} kB", v))
                .unwrap_or_else(|| "n/a".to_string())
        );
        eprintln!(
            "  self oom_score before: {}",
            record
                .snapshot_before
                .self_oom_score
                .map(|v| v.to_string())
                .unwrap_or_else(|| "n/a".to_string())
        );
        if let Some(secs) = record.before_secs_before_death {
            eprintln!("  snapshot age: {:.1}s before death", secs);
        }

        // Decide whether to restart
        let should_restart = match policy {
            RestartPolicy::Never => false,
            RestartPolicy::OnFailure => {
                signal.is_some() || exit_code.map_or(true, |c| c != 0)
            }
            RestartPolicy::Smart => {
                let mem_available = record.snapshot_at_death.mem_available_kb;
                let was_killed_by_kernel = signal == Some(9); // SIGKILL
                let mem_pressure = mem_available.map_or(false, |m| m < 100_000); // < 100MB

                if was_killed_by_kernel && mem_pressure {
                    eprintln!(
                        "[sakshin] SIGKILL with low memory ({:?} kB available)",
                        mem_available
                    );
                    eprintln!("[sakshin] waiting for memory to recover...");

                    let wait_start = Instant::now();
                    loop {
                        let (mem_avail_now, mem_total) = read_meminfo();
                        let threshold = mem_total.map_or(150_000, |t| t / 5);
                        let recovered = mem_avail_now.map_or(true, |m| m > threshold);
                        if recovered || wait_start.elapsed() > Duration::from_secs(300) {
                            break;
                        }
                        thread::sleep(Duration::from_secs(5));
                    }
                    true
                } else {
                    signal.is_some() || exit_code.map_or(true, |c| c != 0)
                }
            }
        };

        if !should_restart {
            eprintln!("[sakshin] not restarting (policy: {:?})", policy);
            break;
        }

        restart_count += 1;
        eprintln!(
            "[sakshin] restarting (attempt {}/{})",
            restart_count, max_restarts
        );

        // Reset termination signal for next iteration
        termination_flag.store(false, Ordering::Relaxed);
    }

    running.store(false, Ordering::Relaxed);
    let _ = snapshot_handle.join();

    Ok(())
}

fn signal_name(sig: i32) -> &'static str {
    match sig {
        1 => "SIGHUP",
        2 => "SIGINT",
        3 => "SIGQUIT",
        4 => "SIGILL",
        5 => "SIGTRAP",
        6 => "SIGABRT",
        7 => "SIGBUS",
        8 => "SIGFPE",
        9 => "SIGKILL",
        10 => "SIGUSR1",
        11 => "SIGSEGV",
        12 => "SIGUSR2",
        13 => "SIGPIPE",
        14 => "SIGALRM",
        15 => "SIGTERM",
        _ => "UNKNOWN",
    }
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser)]
#[command(name = "sakshin")]
#[command(about = "Direct witness of process death on Android/Termux")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a command under supervision
    Run {
        /// Command to run (with arguments)
        #[arg(required = true, trailing_var_arg = true)]
        cmd: Vec<String>,

        /// Restart policy: never, on-failure, smart
        #[arg(long, default_value = "smart")]
        restart: String,

        /// Maximum restart attempts
        #[arg(long, default_value_t = 10)]
        max_restarts: u32,

        /// Snapshot interval in seconds
        #[arg(long, default_value_t = 5)]
        snapshot_interval: u64,
    },

    /// Show death history
    Deaths {
        /// Maximum number of records to show
        #[arg(long, default_value_t = 20)]
        limit: usize,

        /// Output format: table or json
        #[arg(long, default_value = "table")]
        format: String,
    },

    /// Export all death records as JSON
    Export,
}

fn print_death_table(records: &[DeathRecord]) {
    if records.is_empty() {
        println!("No death records found.");
        return;
    }

    println!(
        "{:<6} {:<20} {:<12} {:<10} {:<12} {:<10} {:<8}",
        "PID", "DIED_AT", "SIGNAL", "EXIT", "MEM_AVAIL", "OOM_SELF", "UPTIME"
    );
    println!("{}", "-".repeat(90));

    for rec in records.iter().rev() {
        let died_short = if rec.died_at.len() > 19 {
            &rec.died_at[..19]
        } else {
            &rec.died_at
        };
        let signal_str = rec
            .signal
            .map(|s| format!("{} ({})", s, signal_name(s)))
            .unwrap_or_else(|| "-".to_string());
        let exit_str = rec
            .exit_code
            .map(|c| c.to_string())
            .unwrap_or_else(|| "n/a".to_string());
        let mem_str = rec
            .snapshot_at_death
            .mem_available_kb
            .map(|v| format!("{}M", v / 1024))
            .unwrap_or_else(|| "n/a".to_string());
        let oom_str = rec
            .snapshot_at_death
            .self_oom_score
            .map(|v| v.to_string())
            .unwrap_or_else(|| "n/a".to_string());
        println!(
            "{:<6} {:<20} {:<12} {:<10} {:<12} {:<10} {:<8}",
            rec.pid, died_short, signal_str, exit_str, mem_str, oom_str, rec.uptime_secs
        );
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Run {
            cmd,
            restart,
            max_restarts,
            snapshot_interval,
        } => {
            if cmd.is_empty() {
                bail!("no command specified");
            }
            let policy = RestartPolicy::from_str(&restart)?;
            run_supervisor(&cmd, policy, max_restarts, snapshot_interval)?;
        }
        Commands::Deaths { limit, format } => {
            let db = Connection::open(db_path())?;
            let records = list_deaths(&db, limit)?;
            match format.as_str() {
                "json" => {
                    let json = serde_json::to_string_pretty(&records)?;
                    println!("{}", json);
                }
                "table" => print_death_table(&records),
                _ => bail!("unknown format: {}", format),
            }
        }
        Commands::Export => {
            let db = Connection::open(db_path())?;
            let records = list_deaths(&db, 999999)?;
            let json = serde_json::to_string_pretty(&records)?;
            println!("{}", json);
        }
    }

    Ok(())
}
