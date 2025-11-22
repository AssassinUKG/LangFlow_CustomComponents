import subprocess
import shlex
import platform
import os
import threading
import tempfile
import uuid
import base64
from concurrent.futures import ThreadPoolExecutor

from langflow.custom.custom_component.component import Component
from langflow.io import (
    MessageTextInput,
    Output,
    BoolInput,
    IntInput,
    DictInput,
)
from langflow.schema.data import Data

class ShellExecutionTool(Component):
    """
    Action: execute_shell_command
    Description: "Execute shell commands (CMD, PowerShell, Bash) with streaming, timeout, env vars, working dir, file upload & parallel execution."
    Slug: execute_shell_command
    """
    display_name = "Shell Execution Tool"
    description = (
        "Tool: execute_shell_command — Run shell commands or scripts cross-platform (Windows/Linux) with advanced options."
    )
    icon = "terminal"
    name = "ShellExecutionTool"

    inputs = [
        MessageTextInput(
            name="command",
            display_name="Command",
            info="The shell command or script command to execute.",
            value="whoami",
            tool_mode=True,  # this enables agent usage
        ),
        MessageTextInput(
            name="executor",
            display_name="Executor (auto/cmd/powershell/pwsh/bash/sh)",
            info="Which shell or executor to use.",
            value="auto",
        ),
        MessageTextInput(
            name="working_directory_mode",
            display_name="Working Directory Mode (default/temp/custom)",
            value="default",
        ),
        MessageTextInput(
            name="custom_working_directory",
            display_name="Custom Working Directory (if mode=custom)",
            value="",
        ),
        MessageTextInput(
            name="parallel_commands",
            display_name="Parallel Commands (comma separated)",
            info="Optional additional commands to execute in parallel.",
            value="",
        ),
        MessageTextInput(
            name="file_b64",
            display_name="Base64 Script File Content (optional)",
            info="Base64-encoded script file to execute.",
            value="",
        ),
        MessageTextInput(
            name="file_name",
            display_name="Script File Name (for file_b64)",
            value="",
        ),
        BoolInput(
            name="stream_output",
            display_name="Stream Output (true/false)",
            value=False,
        ),
        IntInput(
            name="timeout",
            display_name="Timeout (seconds)",
            value=20,
        ),
        DictInput(
            name="env_vars",
            display_name="Environment Variables override",
            value={},
        ),
    ]

    outputs = [
        Output(display_name="Result", name="output", method="build_output"),
    ]

    history = []

    def resolve_working_directory(self, mode, custom):
        if mode == "temp":
            return tempfile.gettempdir()
        if mode == "custom" and custom:
            return custom
        return os.getcwd()

    def write_temp_script(self, b64_data, fname):
        if not b64_data:
            return None
        try:
            decoded = base64.b64decode(b64_data)
        except Exception:
            return None

        ext = os.path.splitext(fname)[1] if fname else ".txt"
        temp_path = os.path.join(tempfile.gettempdir(), f"script_{uuid.uuid4()}{ext}")
        with open(temp_path, "wb") as f:
            f.write(decoded)
        return temp_path

    def build_shell_command(self, executor, cmd):
        os_name = platform.system().lower()
        executor = executor.strip().lower()
        if executor == "auto":
            executor = "powershell" if os_name == "windows" else "bash"

        if os_name == "windows":
            if executor == "cmd":
                return ["cmd.exe", "/C", cmd]
            if executor == "powershell":
                return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", cmd]
            if executor == "pwsh":
                return ["pwsh.exe", "-NoProfile", "-Command", cmd]
        if executor == "bash":
            return ["bash", "-c", cmd]
        if executor == "sh":
            return ["sh", "-c", cmd]

        # fallback
        return shlex.split(cmd)

    def stream_reader(self, proc, buffer):
        try:
            for line in iter(proc.stdout.readline, ""):
                if line:
                    buffer.append(line.rstrip())
            for line in iter(proc.stderr.readline, ""):
                if line:
                    buffer.append(f"[stderr] {line.rstrip()}")
        except Exception as e:
            buffer.append(f"[stream-error] {e}")

    def execute(self, cmd, executor, timeout, stream, env_vars, cwd):
        env = os.environ.copy()
        env.update(env_vars or {})
        full_cmd = self.build_shell_command(executor, cmd)

        try:
            proc = subprocess.Popen(
                full_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                cwd=cwd,
            )
            buffer = []
            if stream:
                t = threading.Thread(target=self.stream_reader, args=(proc, buffer))
                t.start()
                proc.wait(timeout=timeout if timeout > 0 else None)
                t.join()
            else:
                stdout, stderr = proc.communicate(timeout=timeout if timeout > 0 else None)
                if stdout:
                    buffer.append(stdout.strip())
                if stderr:
                    buffer.append(f"[stderr]\n{stderr.strip()}")

            return "\n".join(buffer), proc.returncode
        except subprocess.TimeoutExpired:
            proc.kill()
            return "Timed out.", -1
        except Exception as e:
            return f"Execution failed: {e}", -1

    def build_output(self) -> Data:
        cmd = self.command
        executor = self.executor
        wd_mode = self.working_directory_mode
        custom_wd = self.custom_working_directory
        parallel_raw = self.parallel_commands
        file_b64 = self.file_b64
        file_name = self.file_name
        timeout = self.timeout
        stream = self.stream_output
        env_vars = self.env_vars

        cwd = self.resolve_working_directory(wd_mode, custom_wd)

        script_path = self.write_temp_script(file_b64, file_name)
        if script_path:
            ext = os.path.splitext(script_path)[1].lower()
            if ext == ".ps1":
                cmd = f'& "{script_path}"'
            elif ext in [".bat", ".cmd"]:
                cmd = script_path
            elif ext == ".sh":
                cmd = f"bash {script_path}"
            elif ext == ".py":
                cmd = f"python {script_path}"
            else:
                cmd = script_path

        parallel_list = [c.strip() for c in parallel_raw.split(",") if c.strip()]

        output, exit_code = self.execute(cmd, executor, timeout, stream, env_vars, cwd)

        parallel_results = []
        if parallel_list:
            with ThreadPoolExecutor(max_workers=len(parallel_list)) as pool:
                futures = {
                    pool.submit(self.execute, pc, executor, timeout, False, env_vars, cwd): pc
                    for pc in parallel_list
                }
                for fut in futures:
                    pcmd = futures[fut]
                    out, rc = fut.result()
                    parallel_results.append({"command": pcmd, "exit_code": rc, "output": out})

        history_entry = {
            "command": cmd,
            "executor": executor,
            "working_directory": cwd,
            "exit_code": exit_code,
            "output": output,
        }
        self.history.append(history_entry)

        result = {
            "main": {
                "command": cmd,
                "executor": executor,
                "working_directory": cwd,
                "exit_code": exit_code,
                "output": output,
            },
            "parallel": parallel_results,
            "history": self.history,
        }

        data = Data(value=result)
        self.status = data
        return data
