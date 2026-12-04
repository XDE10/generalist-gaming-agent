GGA_DIR_COOLDOWN = os.environ.get("GGA_DIR_COOLDOWN") == "1"
GGA_SAFE_CONTROLLER = os.environ.get("GGA_SAFE_CONTROLLER") == "1"


class DirectionCooldown:
    """Remember only short-lived, visually matched evidence from completed commands."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.previous_failure = None
        self.blocked = {}
        self.verified = {}

    @staticmethod
    def directions(op):
        if op.get("op") == "tap":
            return (op["key"],) if op["key"] in _BORROWED_DIRS else ()
        if op.get("op") == "hold":
            return tuple(key for key in op["keys"] if key in _BORROWED_DIRS)
        return ()

    @staticmethod
    def same_scene(first, second, similar):
        first_image, first_crop = first
        second_image, second_crop = second
        return first_crop == second_crop and similar(first_image, second_image)

    def observe_outcome(self, item, frame, grid, status, moved, similar):
        direction = item["direction"]
        if direction not in _BORROWED_DIRS or "before" not in item:
            self.previous_failure = None
            return
        scene = item["before"], item["crop"]
        if status == "EFFECT" and direction in moved:
            self.verified[direction] = (frame + 10 * grid, scene)
        if status != "NO_EFFECT":
            self.previous_failure = None
            return
        self.verified.pop(direction, None)
        previous = self.previous_failure
        if (previous is not None and previous[0] == direction
                and frame <= previous[1] and self.same_scene(previous[2], scene, similar)):
            self.blocked[direction] = (frame + 10 * grid, scene)
            self.previous_failure = None
        else:
            self.previous_failure = (direction, frame + 10 * grid, scene)

    def active(self, direction, records, frame, scene, similar):
        record = records.get(direction)
        return bool(record and frame < record[0] and self.same_scene(record[1], scene, similar))

    def available_options(self, frame, scene, similar):
        recent_first = sorted(self.verified, key=lambda key: self.verified[key][0], reverse=True)
        return tuple(key for key in recent_first
                     if self.active(key, self.verified, frame, scene, similar)
                     and not self.active(key, self.blocked, frame, scene, similar))

    def filter_program(self, ops, frame, scene, similar):
        should_block = any(self.active(key, self.blocked, frame, scene, similar)
                           for op in ops for key in self.directions(op))
        if not should_block:
            return ops
        # A macro or a chord is a different movement program. Never rewrite its
        # timing or retain unrelated commands from a partially rejected program.
        if len(ops) == 1 and ops[0]["op"] == "tap":
            alternatives = self.available_options(frame, scene, similar)
            if alternatives:
                return [{"op": "tap", "key": alternatives[0], "n": 1}]
        return []


class SafeControllerWrapper:
    """Normalize small key lists without granting new commands or sandbox access."""

    @staticmethod
    def normalize(value):
        if type(value) not in (list, tuple):
            return value, ""
        if len(value) > 4:
            return None, "key sequence must have at most four entries"
        ops = []
        for token in value:
            if type(token) is not str or len(token) > 24 or not re.fullmatch(r"[A-Za-z0-9↑↓←→]+", token):
                return None, "key sequence entries must be simple key names"
            key = norm_key(token)
            if key is None:
                return None, f"unrecognized key: {token}"
            parsed = parse_program(f"tap {key}")
            if len(parsed) != 1 or parsed[0] != {"op": "tap", "key": key, "n": 1}:
                return None, f"key rejected by action parser: {token}"
            ops.extend(parsed)
        return fmt_program(ops), ""

