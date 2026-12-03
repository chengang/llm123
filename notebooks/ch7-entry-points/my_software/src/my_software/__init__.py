# my_software/main.py

"""my_software 宿主: 经 entry_points 发现并加载插件。"""

import sys
from importlib.metadata import entry_points

REGISTRY = {}
GROUP = "my_software.plugins"

def main():
    all_entry_points = entry_points(group=GROUP)
    if len(all_entry_points) == 0:
        print("No plugin found. exit.")
        sys.exit(0)

    for ep in all_entry_points:
        print(f"[host] 发现 {ep.name!r}, 调用 register(REGISTRY)")
        ep.load()(REGISTRY)

    for name, func in sorted(REGISTRY.items()):
        print(f"[host] 执行已注册能力 {name!r} -> {func()}")

if __name__ == "__main__":
    main()
