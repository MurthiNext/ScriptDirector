from __future__ import annotations

from typing import Optional

import psutil


def kill_process_tree(pid: Optional[int]) -> None:
    if pid is None:
        return
    try:
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for child in children:
            child.terminate()
        _, alive = psutil.wait_procs(children, timeout=3)
        for process in alive:
            process.kill()
        parent.terminate()
    except psutil.NoSuchProcess:
        pass
