"""Edax as an opponent, driven over its text protocol.

Each move sends the whole position (setboard) and reads Edax's reply, so the driver
keeps no game state of its own. Edax runs single-threaded with its opening book off.
"""
import os
import re
import subprocess

_MOVE = re.compile(r"Edax plays\s+([A-Ha-h][1-8]|[Pp][Ss])")


class Edax(object):
    def __init__(self, binary, level, cwd=None):
        """binary: path to the Edax executable. cwd: directory holding data/eval.dat
        (defaults to the binary's directory)."""
        binary = os.path.abspath(binary)
        self.p = subprocess.Popen(
            [binary, "-n", "1", "-l", str(int(level)), "-book-usage", "off"],
            cwd=cwd or os.path.dirname(binary),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1)

    def _send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def move(self, my, opp):
        """Square (0-63) Edax plays for the side to move, or -1 for a pass."""
        board = "".join("X" if my >> i & 1 else ("O" if opp >> i & 1 else "-") for i in range(64))
        self._send("setboard " + board + " X")
        self._send("go")
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("Edax exited")
            m = _MOVE.search(line)
            if m:
                break
        mv = m.group(1).upper()
        if mv == "PS":
            return -1
        return (int(mv[1]) - 1) * 8 + ord(mv[0]) - ord("A")

    def close(self):
        try:
            self._send("quit")
            self.p.wait(timeout=3)
        except Exception:
            self.p.kill()
