import argparse
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import ClassVar


class RenderError(Exception):
    """An env file or an argument the Dockerfile cannot be written from."""


@dataclass
class EnvGroup:
    """The comment lines of one block of an env file and the NAME=value lines under them."""

    list_comments: list[str]
    list_assignments: list[tuple[str, str]]


class DockerfileRenderer:
    """Write the image's Dockerfile from Dockerfile.in, common.env and one hardware's env file."""

    RENDER_DIR = pathlib.Path(__file__).resolve().parent
    RENDER_TEMPLATE = "Dockerfile.in"
    RENDER_COMMON_ENV = "common.env"
    RENDER_PLACEHOLDER = "FILL_IN"
    MAP_HARDWARE_TITLES: ClassVar[dict[str, str]] = {
        "b300": "8xB300",
        "b200": "8xB200",
    }
    PATTERN_ASSIGNMENT = re.compile(r"([A-Z_][A-Z0-9_]*)=(.*)")

    def __init__(
        self,
        hardware: str,
        map_paths: dict[str, str],
        deployment: str,
    ) -> None:
        """Hold what one render fills in.

        Args:
            hardware: the hardware name, which picks <hardware>.env
            map_paths: the path ENV of the image, by name, each an absolute path
            deployment: the --deployment name the entrypoint completes with the layout
        """
        if hardware not in self.MAP_HARDWARE_TITLES:
            raise RenderError(f"unknown hardware {hardware}; use one of {', '.join(self.MAP_HARDWARE_TITLES)}")
        for name, path in map_paths.items():
            if not path.startswith("/"):
                raise RenderError(f"{name}={path} is not an absolute path")
        self._hardware = hardware
        self._map_paths = map_paths
        self._deployment = deployment

    def _read_env(self, path: pathlib.Path) -> list[EnvGroup]:
        """The blocks of an env file, split at blank lines; a block of comments alone is the file's header."""
        list_groups = []
        group = EnvGroup(list_comments=[], list_assignments=[])
        for line_number, raw_line in enumerate(path.read_text().splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                if group.list_assignments:
                    list_groups.append(group)
                group = EnvGroup(list_comments=[], list_assignments=[])
                continue
            if line.startswith("#"):
                group.list_comments.append(line)
                continue
            match = self.PATTERN_ASSIGNMENT.fullmatch(line)
            if match is None:
                raise RenderError(f"{path.name}:{line_number}: not a NAME=value line: {line}")
            if match.group(2).strip('"') == self.RENDER_PLACEHOLDER:
                raise RenderError(f"{path.name}:{line_number}: {match.group(1)} is still {self.RENDER_PLACEHOLDER}")
            group.list_assignments.append((match.group(1), match.group(2)))
        if group.list_assignments:
            list_groups.append(group)
        return list_groups

    def _render_env(self) -> str:
        """The ENV lines of common.env then <hardware>.env, each name once."""
        list_groups = [
            EnvGroup(
                list_comments=['# The --deployment name, which the entrypoint completes with "-<layout>"'],
                list_assignments=[("DEEPINFER_SERVER_DEPLOYMENT", self._deployment)],
            ),
            *self._read_env(self.RENDER_DIR / self.RENDER_COMMON_ENV),
            *self._read_env(self.RENDER_DIR / f"{self._hardware}.env"),
        ]
        set_names = set(self._map_paths)
        list_blocks = []
        for group in list_groups:
            for name, _ in group.list_assignments:
                if name in set_names:
                    raise RenderError(f"{name} is set twice; a hardware file adds names, it does not override them")
                set_names.add(name)
            list_lines = [
                *group.list_comments,
                *[f"ENV {name}={value}" for name, value in group.list_assignments],
            ]
            list_blocks.append("\n".join(list_lines))
        return "\n\n".join(list_blocks)

    def render(self) -> str:
        """The Dockerfile's text."""
        list_path_env = [f"ENV {name}={path}" for name, path in self._map_paths.items()]
        map_fills = {
            "@HARDWARE@": self.MAP_HARDWARE_TITLES[self._hardware],
            "@HARDWARE_ENV@": f"{self._hardware}.env",
            "@PATH_ENV@": "\n".join(list_path_env),
            "@ENV@": self._render_env(),
            "@DEEPINFER_ROOT@": self._map_paths["DEEPINFER_ROOT"],
            "@MODEL_DIR@": self._map_paths["DEEPINFER_HF_MODEL_DIR"],
            "@KEY_FILE@": self._map_paths["DEEPINFER_SERVER_API_KEY_FILE"],
            "@LOG_DIR@": self._map_paths["DEEPINFER_SERVER_LOG_DIR"],
        }
        text = (self.RENDER_DIR / self.RENDER_TEMPLATE).read_text()
        for placeholder, fill in map_fills.items():
            text = text.replace(placeholder, fill)
        list_left = sorted(set(re.findall(r"@[A-Z_]+@", text)))
        if list_left:
            raise RenderError(f"{self.RENDER_TEMPLATE} has placeholders render.py does not fill: {', '.join(list_left)}")
        return text


def main() -> int:
    """Write the Dockerfile of one hardware with one node's paths."""
    parser = argparse.ArgumentParser(
        description="Write the DeepSeek-V4.1-Flash image's Dockerfile for one hardware.",
    )
    parser.add_argument(
        "--hardware",
        required=True,
        choices=sorted(DockerfileRenderer.MAP_HARDWARE_TITLES),
    )
    parser.add_argument(
        "--env-prefix",
        required=True,
        help="the conda env the server runs in",
    )
    parser.add_argument(
        "--mooncake-prefix",
        required=True,
        help="the Mooncake Transfer Engine build (holds mooncake/)",
    )
    parser.add_argument(
        "--deepinfer-root",
        required=True,
        help="the DeepInfer checkout with its in-place build",
    )
    parser.add_argument(
        "--recipe-root",
        required=True,
        help="the deepseek-recipe checkout (server-deepinfer, static/tokenizers)",
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="the weights, mounted read-only at run time",
    )
    parser.add_argument(
        "--key-file",
        required=True,
        help="the API key file, its directory mounted read-only at run time",
    )
    parser.add_argument(
        "--jit-root",
        default="/opt/dsv41flash1017-jit",
        help="the JIT caches in the image",
    )
    parser.add_argument(
        "--log-dir",
        default="/var/log/deepinfer",
        help="the access log and the Mooncake logs in the image",
    )
    parser.add_argument(
        "--deployment",
        required=True,
        help="the --deployment name, e.g. deepinfer-<commit>+recipe-<commit>",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
    )
    args = parser.parse_args()
    try:
        text = DockerfileRenderer(
            hardware=args.hardware,
            map_paths={
                "DEEPINFER_SERVER_ENV_PREFIX": args.env_prefix,
                "DEEPINFER_SERVER_MOONCAKE_PREFIX": args.mooncake_prefix,
                "DEEPINFER_ROOT": args.deepinfer_root,
                "DEEPINFER_SERVER_RECIPE_ROOT": args.recipe_root,
                "DEEPINFER_HF_MODEL_DIR": args.model_dir,
                "DEEPINFER_SERVER_API_KEY_FILE": args.key_file,
                "DEEPINFER_SERVER_JIT_ROOT": args.jit_root,
                "DEEPINFER_SERVER_LOG_DIR": args.log_dir,
            },
            deployment=args.deployment,
        ).render()
    except RenderError as err:
        print(f"render.py: {err}", file=sys.stderr)
        return 1
    args.out.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
