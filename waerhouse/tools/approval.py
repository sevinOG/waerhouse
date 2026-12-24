"""When a tool call must still be confirmed, even with auto-approve on.

Auto-approve only skips the user's confirmation prompt (scripts and programs included). Safety filters, the
upload real-photo guard, minors rules, and output checks always still run.
When unsure, ask.
"""

from __future__ import annotations

import re

# Word-boundary command names. Conservative: a hit means the user must confirm.
_DELETE_CMD = re.compile(
    r"(?i)(?:^|[\s;&|`({\x22\x27])(?:rm|del|erase|rmdir|rd|unlink|shred|format|Remove-Item)\b"
)
_REDIRECT = re.compile(r"(^|[\s])>>?(?!\s*(?:nul\b|\$null\b|/dev/null\b|&))")  # > / >> into a file (not nul)
_NETWORK_CMD = re.compile(
    r"(?i)(?:^|[\s;&|`({\x22\x27])(?:curl|wget|Invoke-WebRequest|\biwr\b|\birm\b|"
    r"Invoke-RestMethod|scp|ssh|ftp|sftp|\bnc\b|\bncat\b|\bnetcat\b|"
    r"Send-MailMessage)\b"
)
_GIT_NET = re.compile(r"(?i)\bgit\s+(?:push|clone|lfs|pull|fetch|submodule|remote)\b")
_UNC = re.compile(r"\\\\[A-Za-z0-9_.$-]+\\|(?i:\bnet\s+use\b)")  # \\server\share, mapped drives
# Overwrite / move / truncate: may destroy a file's contents.
_OVERWRITE_CMD = re.compile(
    r"(?i)(?:^|[\s;&|`({\x22\x27])(?:mv|move|ren|rename|Move-Item|Rename-Item|Set-Content|Out-File|Clear-Content|"
    r"Clear-RecycleBin|truncate|dd|cipher|diskpart|mkfs\S*)\b"
)
# Inline code (python -c, node -e, PowerShell -Command, ...) is read too: deleting or reaching the network from inside
# it still asks.
_CODE_DELETE = re.compile(
    r"(?i)shutil\.rmtree|\bos\.(?:remove|unlink|rmdir|removedirs)\b|\.unlink\(|\.rmdir\(|send2trash|"
    r"\bfs\.(?:rm|rmSync|unlink|unlinkSync|rmdir|rmdirSync)\b|robocopy\b[^\n]*/(?:mir|purge)\b|\breg\s+delete\b"
)
_CODE_NETWORK = re.compile(
    r"(?i)\bimport\s+requests\b|\brequests\.(?:get|post|put|patch|delete|head|request|Session)\b|\burllib|\bhttp\.client\b|\bhttp\.server\b|\bsocket\.|\bhttpx\b|\baiohttp\b|"
    r"\bsmtplib\b|\bftplib\b|\bparamiko\b|\bfetch\(|Net\.WebClient|New-Object\s+\S*Net\.|Net\.Http|"
    r"Invoke-Command|Enter-PSSession|Start-BitsTransfer|\bbitsadmin\b|\bcertutil\b|\bmshta\b|Test-NetConnection|"
    r"\bping\b|\bnslookup\b"
)
# Code we cannot read at all (an encoded PowerShell command) and anything that asks for admin rights still ask.
_UNREADABLE = re.compile(r"(?i)\s-(?:e|ec|enc|encodedcommand)\s|FromBase64String")
_ELEVATE = re.compile(r"(?i)(?:^|[\s;&|`({\x22\x27])(?:sudo|runas|gsudo)\b|-Verb\s+RunAs")
_SYSTEM = re.compile(r"(?i)(?:^|[\s;&|`({\x22\x27])(?:reg\s+(?:add|import)|schtasks\s+/create|sc\s+(?:create|config|delete)|setx)\b")
_URL = re.compile(r"(?i)https?://|discord(?:app)?\.com|\bwebhook\b")
_INSTALL = re.compile(
    r"(?i)(?:^|[\s;&|`({\x22\x27])(?:(?:pip3?|uv|conda)\s+(?:install|add)|uv\s+pip\s+install|"
    r"(?:npm|yarn|pnpm)\s+(?:add|install)|winget(?:\s+install)?|choco(?:\s+install)?|"
    r"apt(?:-get)?\s+install|brew\s+install|"
    r"ollama\s+(?:pull|run|create|rm|push|cp|serve)|(?:huggingface-cli|\bhf)\s+download|"
    r"pip3?\s+download|npx|pipx|(?:dnf|yum|pacman|snap|zypper|apk)\s|apt(?:-get)?\s|scoop|"
    r"Install-Module|Install-Package|Install-Script|Add-AppxPackage|msiexec|cargo\s+install|go\s+install|gem\s+install)\b"
)


def _blob(tool_name: str, arguments: dict | None) -> str:
    args = arguments or {}
    parts = [str(tool_name or ""), str(args.get("command") or "")]
    for key, value in args.items():
        if key == "command":
            continue
        parts.append(str(value) if not isinstance(value, (dict, list)) else str(value))
    return " ".join(parts)


def always_ask(tool_name: str, arguments: dict | None = None) -> str:
    """A non-empty reason when this call must always be confirmed by the user.

    With auto-approve on, everything else runs without a prompt, including scripts and programs (python, pytest,
    PowerShell, python -c, builds and tests): the user's choice. Never empty when the command may delete or overwrite
    files, leave the machine or send data over the network, or install/download software or models; also asks for
    admin rights, Windows system changes, and code it cannot read (an encoded command).
    """
    args = arguments if isinstance(arguments, dict) else {}
    command = str(args.get("command") or "")
    if str(tool_name or "") == "shell" and not command.strip():
        return "empty command"
    text = command or _blob(tool_name, args)
    if (_DELETE_CMD.search(text) or _OVERWRITE_CMD.search(text) or _CODE_DELETE.search(text)
            or (_REDIRECT.search(command) if command else False)):
        return "this command may delete or overwrite files"
    if (_NETWORK_CMD.search(text) or _GIT_NET.search(text) or _URL.search(text) or _UNC.search(text)
            or _CODE_NETWORK.search(text)):
        return "this command may leave this computer or send data over the network"
    if _INSTALL.search(text) or re.search(r"(?i)\b-m\s+(?:pip|ensurepip)\b", text):
        return "this command may install or download software or models"
    if _UNREADABLE.search(text):
        return "this command is encoded, so it cannot be checked"
    if _ELEVATE.search(text):
        return "this command asks for administrator rights"
    if _SYSTEM.search(text):
        return "this command changes Windows system settings"
    return ""
