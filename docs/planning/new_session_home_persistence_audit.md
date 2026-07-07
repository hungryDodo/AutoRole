# New Session Home Persistence Audit

**Date:** 2026-05-03
**Session:** Container startup validation

---

## Home Directory Contents

```
drwxr-xr-x 14 appuser appuser 4096 May  3 10:08 /home/appuser/.claude
drwxr-x  6 appuser appuser 4096 Apr 21 19:00 /home/appuser/.codex
drwx------  3 appuser appuser 4096 Apr 26 14:51 /home/appuser/.copilot
drwxr-xr-x  5 appuser appuser 4096 Apr 22 05:05 /home/appuser/.espressif
drwx------  2 appuser appuser 4096 May  3 08:03 /home/appuser/.gnupg
drwxr-x  6 appuser appuser 4096 Apr 22 09:37 /home/appuser/.local
drwx------  2 appuser appuser 4096 Apr 30 18:29 /home/appuser/.ssh
drwxr-x  3 appuser appuser 4096 Apr 22 04:36 /home/appuser/esp
```

---

## Key Directory Status

| Directory | Status | Notes |
|-----------|--------|-------|
| `~/.claude` | EXISTS | 14 subdirs, owned by appuser:appuser |
| `~/.codex` | EXISTS | 6 subdirs, from previous session |
| `~/.copilot` | EXISTS | Restricted permissions (700) |
| `~/.local` | EXISTS | Standard home subdir |
| `~/.ssh` | EXISTS | Restricted permissions (700) |
| `~/esp` | EXISTS | ESP-IDF installation |

---

## ESP-IDF Status

```
test -f ~/esp/esp-idf/export.sh && echo "ESP-IDF export.sh exists"
Result: ESP-IDF export.sh exists
```

ESP-IDF is present at `~/esp/esp-idf/` and the `export.sh` script is available.
The `get_idf` alias is defined in `~/.bashrc`:
```bash
alias get_idf='. $HOME/esp/esp-idf/export.sh'
```

---

## .bashrc Configuration

From `~/.bashrc` tail (last 30 lines):

```bash
glm_inf() {
  ANTHROPIC_AUTH_TOKEN="$INFINI_KEY" \
  ANTHROPIC_BASE_URL="https://cloud.infini-ai.com/maas" \
  API_TIMEOUT_MS=3000000 \
  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
  ANTHROPIC_DEFAULT_SONNET_MODEL="glm-5" \
  ANTHROPIC_DEFAULT_OPUS_MODEL="glm-5" \
  ANTHROPIC_DEFAULT_HAIKU_MODEL="glm-5" \
  claude "$@"
}

kimi_inf() {
  ANTHROPIC_AUTH_TOKEN="$INFINI_KEY" \
  ANTHROPIC_BASE_URL="https://cloud.infini-ai.com/maas" \
  API_TIMEOUT_MS=3000000 \
  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
  ANTHROPIC_MODEL="kimi-k2.5" \
  claude "$@"
}

export PATH="$HOME/.local/bin:$PATH"

alias get_idf='. $HOME/esp/esp-idf/export.sh'
```

---

## Claude Settings

```
-rwxrwxrwx 1 appuser appuser 699 Apr 26 11:51 /home/appuser/.claude/settings.json
```

Claude settings file exists and is readable.

---

## SSH Key Status

```
drwx------ 2 appuser appuser 4096 Apr 30 18:29 /home/appuser/.ssh
```

SSH directory exists with correct permissions (700).

---

## Answers to Key Questions

### 1. Is .claude present?
**YES.** `/home/appuser/.claude` exists with 14 subdirectories.

### 2. Is .codex present?
**YES.** `/home/appuser/.codex` exists with 6 subdirectories.

### 3. Is .local present?
**YES.** `/home/appuser/.local` exists.

### 4. Is .ssh present with reasonable permissions?
**YES.** `/home/appuser/.ssh` exists with mode 700 (restricted to owner).

### 5. Is esp/esp-idf present?
**YES.** `/home/appuser/esp` exists with ESP-IDF at `~/esp/esp-idf/`.

### 6. Does .bashrc have get_idf or PATH settings?
**YES.** `.bashrc` defines:
- `get_idf` alias (`. $HOME/esp/esp-idf/export.sh`)
- `PATH` includes `$HOME/.local/bin:$PATH`
- Function aliases for `glm_inf` and `kimi_inf` (custom model providers)

### 7. Is manual `source ~/.bashrc` needed?
**NO.** The ESP-IDF environment is already pre-initialized in this container session. The PATH already contains ESP-IDF component paths, ESP-IDF Python environment, and ESP-IDF tools. No explicit sourcing required.

---

## Summary

Home directory persistence is intact. All expected directories exist with appropriate permissions. ESP-IDF is installed and accessible. No manual setup required — the container session is fully initialized for ESP-IDF embedded development. For ML training with PyTorch, a separate Python environment will need to be activated.
