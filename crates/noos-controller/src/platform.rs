//! What differs between Linux and Windows.
use std::{fs, io, path::{Path, PathBuf}, time::UNIX_EPOCH};
use tokio::process::Command;

/// The variable that tells Python programs where the user's folder is.
pub const HOME: &str = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
pub const SETUP: &str = if cfg!(windows) { "scripts/setup.ps1" } else { "scripts/setup.sh" };

/// A program of a Python virtual environment.
pub fn venv(env: &Path, program: &str) -> PathBuf {
    if cfg!(windows) { env.join("Scripts").join(format!("{program}.exe")) } else { env.join("bin").join(program) }
}

/// Absolute and without links. Windows marks such paths with \\?\, which many programs do not accept.
pub fn canonical(path: &Path) -> io::Result<PathBuf> {
    let path = path.canonicalize()?;
    #[cfg(windows)]
    if let Some(plain) = path.to_str().and_then(|p| p.strip_prefix(r"\\?\")).filter(|p| p.as_bytes().get(1) == Some(&b':')) {
        return Ok(plain.into());
    }
    Ok(path)
}

/// Changes whenever the program is built again.
pub fn build_id(program: &Path) -> Option<String> {
    let changed = fs::metadata(program).ok()?.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some(format!("{}.{}", changed.as_secs(), changed.subsec_nanos()))
}

pub use system::*;

#[cfg(unix)]
mod system {
    use super::*;
    use std::{os::unix::fs::{DirBuilderExt, OpenOptionsExt}, process::Stdio};

    pub fn private_dir(path: &Path) -> io::Result<()> {
        fs::DirBuilder::new().recursive(true).mode(0o700).create(path)
    }

    /// Options for a file that only this user can read.
    pub fn private_file() -> fs::OpenOptions {
        let mut options = fs::OpenOptions::new();
        options.write(true).mode(0o600);
        options
    }

    pub fn own_program() -> io::Result<PathBuf> { Ok("/proc/self/exe".into()) }

    pub fn alive(pid: u64) -> bool { PathBuf::from(format!("/proc/{pid}")).exists() }

    /// A program that stays when this terminal closes.
    pub fn detached(program: &Path) -> std::process::Command {
        let mut c = std::process::Command::new("setsid");
        c.arg(program);
        c
    }

    /// Lets the functions below reach the child and what it starts, without reaching the controller.
    pub fn own_group(command: &mut Command) -> &mut Command { command.process_group(0) }
    /// Only Windows needs more than a group; see there.
    pub fn own_console(command: &mut Command) -> &mut Command { own_group(command) }

    async fn kill(name: &str, target: String) {
        let _ = Command::new("kill").args([name, "--", &target]).stderr(Stdio::null()).status().await;
    }

    /// Like Ctrl+C: the program can still clean up.
    pub async fn interrupt(pid: u32) { kill("-INT", pid.to_string()).await }
    pub async fn terminate(pid: u32) { kill("-TERM", pid.to_string()).await }
    pub async fn terminate_group(pid: u32) { kill("-TERM", format!("-{pid}")).await }
    pub async fn kill_group(pid: u32) { kill("-KILL", format!("-{pid}")).await }

    /// Waits until the system asks this program to end.
    pub async fn asked_to_end() -> io::Result<()> {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?.recv().await;
        Ok(())
    }
}

#[cfg(windows)]
mod system {
    use super::*;
    use std::{os::windows::process::CommandExt, process::Stdio};
    use windows_sys::Win32::{
        Foundation::{CloseHandle, HANDLE_FLAG_INHERIT, SetHandleInformation, WAIT_TIMEOUT},
        System::{
            Console::{CTRL_BREAK_EVENT, GenerateConsoleCtrlEvent, GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE},
            Threading::{CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW, OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject},
        },
    };

    // Files in the user's folder are already closed to other users, so nothing is added here.
    pub fn private_dir(path: &Path) -> io::Result<()> { fs::create_dir_all(path) }

    pub fn private_file() -> fs::OpenOptions {
        let mut options = fs::OpenOptions::new();
        options.write(true);
        options
    }

    pub fn own_program() -> io::Result<PathBuf> { std::env::current_exe() }

    pub fn alive(pid: u64) -> bool {
        let Ok(pid) = u32::try_from(pid) else { return false };
        // SAFETY: the handle is checked before use and closed once.
        unsafe {
            let process = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
            if process.is_null() { return false }
            let running = WaitForSingleObject(process, 0) == WAIT_TIMEOUT;
            CloseHandle(process);
            running
        }
    }

    /// A program that stays when this terminal closes. Its hidden console is what lets it interrupt its children.
    pub fn detached(program: &Path) -> std::process::Command {
        // Otherwise the program inherits this one's pipes, and `noos | more` never ends.
        for handle in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
            // SAFETY: only changes a flag; an invalid handle makes the call fail.
            unsafe { SetHandleInformation(GetStdHandle(handle), HANDLE_FLAG_INHERIT, 0); }
        }
        let mut c = std::process::Command::new(program);
        c.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
        c
    }

    pub fn own_group(command: &mut Command) -> &mut Command { command.creation_flags(CREATE_NEW_PROCESS_GROUP) }

    /// Also a hidden console of its own. When a rank fails, PyTorch sends Ctrl+C to the others, and Windows gives
    /// that to every program on the same console, this one's caller included. Ends with `terminate_group`, not `interrupt`.
    pub fn own_console(command: &mut Command) -> &mut Command { command.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP) }

    /// Ctrl+Break, since Ctrl+C cannot be sent to one group. The Python helpers treat it like Ctrl+C.
    pub async fn interrupt(pid: u32) {
        // SAFETY: no pointers. Group 0 would be this program too.
        if pid != 0 && unsafe { GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid) } == 0 { kill_group(pid).await }
    }
    pub async fn terminate(pid: u32) { interrupt(pid).await }
    pub async fn terminate_group(pid: u32) { kill_group(pid).await }
    pub async fn kill_group(pid: u32) {
        let _ = Command::new("taskkill").args(["/T", "/F", "/PID", &pid.to_string()])
            .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status().await;
    }

    pub async fn asked_to_end() -> io::Result<()> {
        tokio::signal::windows::ctrl_break()?.recv().await;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_group_can_be_ended() {
        let mut c = if cfg!(windows) { Command::new("ping") } else { Command::new("sleep") };
        c.args(if cfg!(windows) { &["-n", "60", "127.0.0.1"][..] } else { &["60"][..] }).stdout(std::process::Stdio::null());
        let mut child = own_group(&mut c).spawn().unwrap();
        let pid = child.id().unwrap();
        assert!(alive(pid.into()));
        terminate_group(pid).await;
        assert!(!child.wait().await.unwrap().success());
        drop(child);
        assert!(!alive(pid.into()));
    }

    #[test]
    fn canonical_paths_are_plain() {
        assert!(!canonical(&std::env::temp_dir()).unwrap().starts_with(r"\\?\"));
    }
}
