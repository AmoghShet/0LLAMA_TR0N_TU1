# ARES

A terminal harness for local Ollama models, styled after the Grid. ARES answers in character, and can act: read and change files, run commands, search the web, listen and speak — showing each action plainly and asking before anything that changes your machine.

Unofficial fan project inspired by the TRON films; not affiliated with or endorsed by Disney.

Tested on macOS 27 with Ollama 0.40.21, Python 3.10 and Textual 6.6.

## Start

```bash
pip install -r requirements.txt
bin/ares
```

Run `bin/ares` from the project folder you want ARES to work in: that folder is its workspace. An alias makes it available everywhere (a symlink will not work):

```bash
alias ares="/path/to/this/repo/bin/ares"
```

Options: `--workspace PATH`, `--base-url URL` (default `http://localhost:11434`), `--model NAME`.

## Modules

ARES pins every request to an 8,192-token context. The recommended module is `qwen3.5:4b`. `/tools` shows what the current module can do; `/switch model <name>` changes it; `/rescan` reloads the list after `ollama pull`.

## Commands

`/help` lists them. Keys: `ctrl+p` prompt, `ctrl+t` modules, `ctrl+l` clear, `esc` interrupt, `ctrl+c` quit.

## Where things are kept

- Memories and the last module: `~/.tron_ares_state.json` (shared with version 1).
- Session traces and long command output: `~/.ares/`.
- Set `ARES_HOME` to keep all of that somewhere else.

## Development

```bash
python3 -m pytest            # offline suite, no model needed
python3 -m pytest -m live    # short checks against a real model
```
