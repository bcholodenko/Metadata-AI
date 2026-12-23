"""Terminal output, prompts, pausing and interruptible work."""

import concurrent.futures
import os
import re
import sys
import threading
from typing import Optional

from rich.console import Console
from rich.markup import escape


console = Console()


def esc(value):
    """Escape external text (file names, model replies, errors) for *console*.

    Rich treats ``[word]`` as a style: unescaped, "[scan] 1.jpg" loses part of
    its name and text such as "[/exit]" raises an error.
    """
    return escape(str(value))


def quote_path(p: str) -> str:
    """Return a shell-displayable version of *p* for use in hint messages."""
    import platform
    if platform.system() == "Windows":
        return '"' + p.replace('"', '\\"') + '"'
    import shlex
    return shlex.quote(p)


def strip_shell_escapes(p: str) -> str:
    """Remove bash/zsh backslash-escapes from a pasted path.

    On Windows, backslashes are path separators and must not be removed, so
    the string is returned unchanged.  On POSIX systems the shell typically
    escapes spaces and special characters with a leading backslash; this
    function strips those escape characters so the path resolves correctly.

    Defined at module level (not inside ``__main__``) so it is available to
    callers that import this module rather than running it directly.
    """
    import platform
    if platform.system() == "Windows":
        return p
    return re.sub(r'\\(.)', r'\1', p)


# Set by --yes: every prompt silently takes its default.
unattended = False

# Cache for the one-time CPR terminal probe (None = not yet tested).
_CPR_SUPPORTED: Optional[bool] = None


def check_cpr() -> bool:
    """Return True if the terminal supports Cursor Position Reports (CPR).

    questionary / prompt_toolkit send an ESC[6n escape sequence and wait for
    the terminal to echo back its cursor position.  Terminals that do not
    implement CPR (tmux, screen, some SSH sessions, VS Code's integrated
    terminal in certain modes, etc.) never respond, causing prompt_toolkit to
    print::

        WARNING: your terminal doesn't support cursor position requests (CPR).

    We probe once at first call, cache the result, and return False for
    incapable terminals so the callers fall through to the plain-text
    fallback instead of triggering the warning.

    On Windows the CPR warning never appears (prompt_toolkit uses the Win32
    Console API there), so we return True immediately to preserve the
    arrow-key UI on Windows.
    """
    global _CPR_SUPPORTED
    if _CPR_SUPPORTED is not None:
        return _CPR_SUPPORTED

    # Must be a real interactive terminal on both stdin and stdout.
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        _CPR_SUPPORTED = False
        return False

    import platform
    if platform.system() == "Windows":
        # Windows uses Win32 Console API — no CPR dance needed.
        _CPR_SUPPORTED = True
        return True

    try:
        import termios
        import tty
        import select as _sel

        fd  = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            # Request cursor position.
            sys.stdout.write("\033[6n")
            sys.stdout.flush()
            # Give the terminal up to 150 ms to reply.
            ready, _, _ = _sel.select([sys.stdin], [], [], 0.15)
            if not ready:
                _CPR_SUPPORTED = False
                return False
            # Read the response: ESC [ <row> ; <col> R
            buf = ""
            while len(buf) < 32:
                ch = os.read(fd, 1).decode("ascii", errors="ignore")
                buf += ch
                if ch == "R":
                    break
            _CPR_SUPPORTED = bool(re.search(r'\x1b\[\d+;\d+R', buf))
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    except Exception:
        _CPR_SUPPORTED = False

    return _CPR_SUPPORTED


def confirm(prompt: str, default_yes: bool = False) -> bool:
    """Display a yes/no prompt (Rich markup allowed) and return the answer."""
    if unattended:
        return default_yes
    hint = esc("[Y/n]" if default_yes else "[y/N]")
    try:
        ans = console.input(f"\n[bold]{prompt}[/bold] {hint} ").strip().lower()
    except EOFError:
        return default_yes
    if not ans:
        return default_yes
    return ans.startswith("y")


def ask(prompt: str, default: str = "") -> str:
    """Display a styled text prompt and return the user's input."""
    if unattended:
        return default
    hint = f" [[dim]{esc(default)}[/dim]]" if default else ""
    try:
        val = console.input(f"[bold]{prompt}[/bold]{hint} ").strip()
    except EOFError:
        return default
    return val or default


def confirm_menu(prompt: str, default_yes: bool = False) -> bool:
    """Display a Yes/No arrow-key questionary select."""
    if unattended:
        return default_yes
    try:
        import questionary
        if check_cpr():
            yes_choice = questionary.Choice("Yes", value=True)
            no_choice  = questionary.Choice("No",  value=False)
            result = questionary.select(
                prompt,
                choices=[yes_choice, no_choice],
                default=yes_choice if default_yes else no_choice,
            ).unsafe_ask()   # unlike ask(), lets Ctrl-C through
            return result
    except ImportError:
        pass
    return confirm(prompt, default_yes=default_yes)


def format_eta(seconds: float) -> str:
    """Format a duration in seconds as a human-readable ETA string."""
    if seconds < 60:
        return f"~{int(seconds)}s"
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"~{m}m {s:02d}s"
    if seconds < 86400:
        h, rem = divmod(int(seconds), 3600)
        m = rem // 60
        return f"~{h}h {m:02d}m"
    d, rem = divmod(int(seconds), 86400)
    h = rem // 3600
    return f"~{d}d {h:02d}h"


# ---------------------------------------------------------------------------
# Pause-on-keypress machinery
#
# A background daemon thread watches stdin for input using select() on POSIX
# or msvcrt.kbhit() on Windows.  When the user types p + Enter the
# _PAUSE_EVENT is set.  The main photo loop checks the event at the top of
# each iteration (between photos, not mid-VLM-call).
#
# Raw-mode tty is deliberately avoided: setraw() intercepts Ctrl-C before
# Python's signal handler can catch it, which makes the app appear frozen.
# Using select() + normal line-mode read leaves signal handling intact.
# ---------------------------------------------------------------------------
_PAUSE_EVENT   = threading.Event()
_STOP_LISTENER = threading.Event()


def _keypress_listener():
    """Background thread: set _PAUSE_EVENT when the user types p (+ Enter)."""
    if not sys.stdin.isatty():
        return
    try:
        import platform
        if platform.system() == "Windows":
            import msvcrt, time as _time
            while not _STOP_LISTENER.is_set():
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch.lower() == 'p':
                        _PAUSE_EVENT.set()
                else:
                    _time.sleep(0.05)
        else:
            import select
            buf = b""
            while not _STOP_LISTENER.is_set():
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not ready:
                    continue
                try:
                    chunk = os.read(sys.stdin.fileno(), 64)
                except OSError:
                    break
                if not chunk:  # EOF
                    break
                buf += chunk
                # Process any complete lines
                while b'\n' in buf:
                    line, buf = buf.split(b'\n', 1)
                    if line.strip().lower() == b'p':
                        _PAUSE_EVENT.set()
    except Exception:
        pass


_PAUSE_LISTENER_THREAD = None   # module-level handle so stop can join it


def start_pause_listener():
    """Start the background keypress listener thread.

    Safe to call multiple times (e.g. after a resume): clears the stop-event
    before spawning so the new thread doesn't exit immediately.
    """
    global _PAUSE_LISTENER_THREAD
    if not sys.stdin.isatty():
        return
    _STOP_LISTENER.clear()
    _PAUSE_LISTENER_THREAD = threading.Thread(
        target=_keypress_listener, daemon=True, name="pause-listener"
    )
    _PAUSE_LISTENER_THREAD.start()


def stop_pause_listener():
    """Signal the keypress listener thread to exit and wait for it to finish.

    Joining with a short timeout ensures the thread has released stdin before
    the main thread calls console.input() — eliminating the race where both
    readers compete for the same file descriptor.
    """
    global _PAUSE_LISTENER_THREAD
    _STOP_LISTENER.set()
    if _PAUSE_LISTENER_THREAD is not None and _PAUSE_LISTENER_THREAD.is_alive():
        _PAUSE_LISTENER_THREAD.join(timeout=0.5)   # 0.5 s > select() poll interval (0.1 s)
    _PAUSE_LISTENER_THREAD = None


def check_for_pause():
    """If the user pressed p, print a pause message and wait for Enter.

    The background listener thread is stopped before we block on stdin and
    restarted afterward.  This prevents the race condition where the listener
    consumes the resume-Enter keystroke and immediately re-sets _PAUSE_EVENT,
    causing the app to pause again on the very next photo.
    """
    if not _PAUSE_EVENT.is_set():
        return
    _PAUSE_EVENT.clear()

    # Hand stdin back to the main thread exclusively so the listener cannot
    # race with console.input() over the same file descriptor.
    stop_pause_listener()

    console.print(
        "\n[bold yellow]⏸  Paused[/bold yellow] [dim]— press Enter to continue, "
        "or Ctrl-C to quit (progress is saved).[/dim]"
    )
    try:
        console.input("")
    except KeyboardInterrupt:
        raise   # let Ctrl-C propagate normally
    except EOFError:
        pass

    # Discard any event queued while we were waiting (e.g. user typed p again),
    # then hand stdin back to the listener thread.
    _PAUSE_EVENT.clear()
    start_pause_listener()

    console.print("[bold green]▶  Resuming…[/bold green]\n")


def run_interruptible(fn, *args, poll_interval=0.15, **kwargs):
    """Run a VLM call in a background thread, polling for pause/interrupt.

    While waiting, checks for pause/Ctrl-C every poll_interval seconds
    so the user is not stuck waiting a full VLM round-trip before the
    pause takes effect.  The thread is a daemon, so Ctrl-C abandons the
    request instead of waiting for it; exiting then closes the connection.
    """
    future = concurrent.futures.Future()

    def work():
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as e:
            future.set_exception(e)

    threading.Thread(target=work, daemon=True, name="vlm-request").start()
    while True:
        concurrent.futures.wait([future], timeout=poll_interval)
        if future.done():
            return future.result()
        check_for_pause()
