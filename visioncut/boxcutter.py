from dataclasses import dataclass
from typing import List, Tuple

from .logger import get_logger

logger = get_logger(__name__)


@dataclass
class Box:
    x: int
    y: int
    width: int
    height: int

    def to_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)


class BoxCutter:
    """
    Generate screen regions for slicing, cutting, and tiling based on resolution.
    """

    def __init__(self, resolution: Tuple[int, int] = (1920, 1080)):
        self._size = resolution
        logger.debug(f"Initialized BoxCutter with resolution {self._size}")

    @property
    def size(self) -> Tuple[int, int]:
        return self._size

    @size.setter
    def size(self, value):
        raise AttributeError("Use set_resolution() to change the resolution.")

    def set_resolution(self, resolution: Tuple[int, int]):
        logger.info(f"Updating resolution from {self._size} to {resolution}")
        self._size = resolution

    def validate(
        self,
        start: float = None,
        span: float = None,
        x: int = None,
        y: int = None,
        width: int = None,
        height: int = None,
    ):
        if start is not None and span is not None:
            if not (0.01 <= start <= 0.999):
                raise ValueError("start must be between .01 and .999")
            if not (0.01 <= span <= 0.999):
                raise ValueError("span must be between .01 and .999")

        if all(v is not None for v in (x, y, width, height)):
            sx, sy = self._size
            if not (1 <= x <= sx - 1):
                raise ValueError(f"x must be between 1 and {sx - 1}")
            if not (1 <= y <= sy - 1):
                raise ValueError(f"y must be between 1 and {sy - 1}")
            if width > sx - x:
                raise ValueError(f"width exceeds screen width at x, max: {sx - x - 1}")
            if height > sy - y:
                raise ValueError(f"height exceeds screen height at y, max: {sy - y - 1}")

    def slice_box(
        self, direction: str = "horizontal", start: float = 0.5, span: float = 0.1
    ) -> Tuple[int, int, int, int]:
        self.validate(start=start, span=span)
        direction = direction.lower()
        logger.info(f"Slicing box: direction={direction}, start={start}, span={span}")

        if direction in ("v", "vert"):
            direction = "vertical"
        elif direction in ("h", "hor"):
            direction = "horizontal"

        sx, sy = self._size
        if direction == "horizontal":
            x, y = 1, sy * start
            w, h = sx - 5, sy * span
        elif direction == "vertical":
            x, y = sx * start, 1
            w, h = sx * span, sy - 5
        else:
            raise ValueError(f"Invalid direction: {direction}")

        return self._to_int_tuple(x, y, w, h)

    def cut_box(self, start: float = 0.2, span: float = 0.6) -> Tuple[int, int, int, int]:
        self.validate(start=start, span=span)
        sx, sy = self._size
        x = sx * start
        y = sy * start
        w = sx * span
        h = sy * span
        return self._to_int_tuple(x, y, w, h)

    def cut_coords(
        self, x: int = 10, y: int = 10, width: int = 200, height: int = 100
    ) -> Tuple[int, int, int, int]:
        self.validate(x=x, y=y, width=width, height=height)
        return self._to_int_tuple(x, y, width, height)

    def cut_boxes(self, rows: int = 5, columns: int = 5) -> List[Tuple[int, int, int, int]]:
        logger.info(f"Cutting {rows}x{columns} grid")
        sx, sy = self._size
        box_width = sx / columns
        box_height = sy / rows
        regions = []
        for row in range(rows):
            for col in range(columns):
                x = col * box_width
                y = row * box_height
                regions.append(self._to_int_tuple(x, y, box_width, box_height))
        return regions

    def cut_area(self, label: str) -> Tuple[int, int, int, int]:
        label = label.lower()
        logger.info(f"Cutting screen area: {label}")
        sx, sy = self._size
        half_x = sx * 0.5
        half_y = sy * 0.5
        mapping = {
            "tl": (0, 0, half_x, half_y),
            "tr": (half_x, 0, half_x, half_y),
            "bl": (0, half_y, half_x, half_y),
            "br": (half_x, half_y, half_x, half_y),
            "l": (0, 0, half_x, sy),
            "r": (half_x, 0, half_x, sy),
            "t": (0, 0, sx, half_y),
            "b": (0, half_y, sx, half_y),
        }
        if label not in mapping:
            raise ValueError(f"Unsupported area label: {label}")
        return self._to_int_tuple(*mapping[label])

    def _to_int_tuple(x: float, y: float, w: float, h: float) -> Tuple[int, int, int, int]:
        return tuple(map(int, (x, y, w, h)))
