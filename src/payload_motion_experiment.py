#!/usr/bin/env python3
"""Hold an object on the suction cup and move the arm, to record how the chamber
pressures respond while the load speeds up, cruises and slows down.

The vacuum and the object are yours: the script brings the cup to the start
point, waits while you switch the vacuum on and press the object on, and then
only moves the arm.

Every move starts and ends at one jogged start point, and every point of it is
checked to lie within start +/- --distance on each axis before the arm moves.
Straight moves go out and back; a square runs its four sides in the
horizontal plane; a circle runs one loop through the start point; a rotation
turns the tool about its own point without moving it. Jog the start point once (no object on),
watch the --rehearse pass trace every move slowly, then run for real:

    ros2 run suction_cup payload_motion_experiment.py --jog --rehearse
    ros2 run suction_cup payload_motion_experiment.py --mass 200
    ros2 run suction_cup payload_motion_experiment.py --dry-run

One move per condition: each of --moves at each speed in --speeds (and each
acceleration in --accs), slowest first, so a weak seal shows up on the gentlest
moves. Linear moves run along the robot base axes; sq+/sq- run a horizontal
square of side --distance (counter-clockwise / clockwise seen from above,
stopping at each corner); ci+/ci- run one horizontal circle of diameter
--distance at constant speed between a speed-up and a slow-down; rx/ry tilt the
tool about the base x/y axes and rz twists it about the vertical, all about the
TCP. Squares and circles use the linear speeds and accelerations.

The .mat holds the usual topics plus:
  tcp_trace   time, actual TCP pose (6), actual TCP speed (6), target TCP speed
              (6) from RTDE at about 125 Hz. Differentiate the target speed for
              the commanded acceleration.
  move_table  one row per move, columns in move_columns: out/back start and end
              times on the same clock as the logged topics.
/sync carries move_index * 10 + event: 1 out starts, 2 out ends, 3 back starts,
4 back ends. 0 is the baseline before the first move.
"""

import argparse
import json
import math
import os
import signal
import sys
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

START_FILE = os.path.expanduser("~/.ros/suction_cup_payload_start.json")

EVENT_BASELINE = 0
EVENT_OUT_START = 1
EVENT_OUT_END = 2
EVENT_BACK_START = 3
EVENT_BACK_END = 4
MAX_MOVES = (32767 - 9) // 10

# Hard limits, kept below anything abrupt. Raising one means editing this file
# on purpose, not a typo on the command line.
MAX_DISTANCE = 0.15      # m
MAX_ANGLE = 30.0         # deg
MAX_SPEED = 0.50         # m/s
MAX_ACC = 3.0            # m/s^2
MAX_ROT_SPEED = 90.0     # deg/s
MAX_ROT_ACC = 180.0      # deg/s^2
# Rehearsal pace: slow enough to watch every move and hit the e-stop.
REHEARSE_SPEED = 0.05
REHEARSE_ACC = 0.25
REHEARSE_ROT_SPEED = 10.0
REHEARSE_ROT_ACC = 30.0
# Moves to and from the start point, carrying an object or not.
APPROACH_SPEED = 0.05
APPROACH_ACC = 0.25

MOVE_NAMES = ("x+", "x-", "y+", "y-", "z+", "z-",
              "sq+", "sq-", "ci+", "ci-",
              "rx+", "rx-", "ry+", "ry-", "rz+", "rz-")
KIND_LINEAR, KIND_ROTATION, KIND_SQUARE, KIND_CIRCLE = 0, 1, 2, 3
MOVE_COLUMNS = ("index, kind (0 linear, 1 rotation, 2 square, 3 circle), axis "
                "(0 x, 1 y, 2 z; 2 for square/circle), sign (square/circle: +1 "
                "counter-clockwise, -1 clockwise seen from above), speed (m/s or "
                "deg/s), acc (m/s^2 or deg/s^2), "
                "t_out_start, t_out_end, t_back_start, t_back_end (square and "
                "circle end where they start: back times equal t_out_end)")
TCP_COLUMNS = ("t, x, y, z, rx, ry, rz, vx, vy, vz, wx, wy, wz, "
               "target vx, vy, vz, wx, wy, wz")


def parse_list(text, flag):
    try:
        values = [float(item) for item in text.split(",") if item.strip()]
    except ValueError:
        raise ValueError("%s: '%s' is not a comma-separated list of numbers."
                         % (flag, text))
    if not values:
        raise ValueError("%s is empty." % flag)
    return values


def parse_moves(text):
    moves = [item.strip().lower() for item in text.split(",") if item.strip()]
    unknown = [move for move in moves if move not in MOVE_NAMES]
    if unknown:
        raise ValueError("--moves: unknown %s; choose from %s."
                         % (", ".join(unknown), ",".join(MOVE_NAMES)))
    if not moves:
        raise ValueError("--moves is empty.")
    return moves


def plan_moves(args):
    """The moves in run order: slowest speed first, then each acceleration,
    then --moves in the order given. Each is a dict the runner and the move
    table both read."""
    moves = parse_moves(args.moves)
    linear = [m for m in moves if m[0] in "xyz"]
    paths = [m for m in moves if m[:2] in ("sq", "ci")]
    rotary = [m for m in moves if m.startswith("r")]
    if args.rehearse:
        lin_conditions = [(REHEARSE_SPEED, REHEARSE_ACC)]
        rot_conditions = [(REHEARSE_ROT_SPEED, REHEARSE_ROT_ACC)]
    else:
        lin_conditions = [(v, a) for v in sorted(parse_list(args.speeds, "--speeds"))
                          for a in sorted(parse_list(args.accs, "--accs"))]
        rot_conditions = [(w, args.rot_acc) for w in
                          sorted(parse_list(args.rot_speeds, "--rot-speeds"))]
    plan = []
    for speed, acc in lin_conditions:
        for name in linear:
            plan.append(dict(name=name, kind=0, axis="xyz".index(name[0]),
                             sign=1.0 if name[1] == "+" else -1.0,
                             speed=speed, acc=acc))
    for speed, acc in lin_conditions:
        for name in paths:
            plan.append(dict(name=name,
                             kind=KIND_SQUARE if name.startswith("sq") else KIND_CIRCLE,
                             axis=2, sign=1.0 if name[2] == "+" else -1.0,
                             speed=speed, acc=acc))
    for speed, acc in rot_conditions:
        for name in rotary:
            plan.append(dict(name=name, kind=1, axis="xyz".index(name[1]),
                             sign=1.0 if name[2] == "+" else -1.0,
                             speed=speed, acc=acc))
    return plan


def validate_args(args):
    """Refuse anything outside the hard limits before the arm moves."""
    if not 0.0 < args.distance <= MAX_DISTANCE:
        raise ValueError("--distance must be in (0, %.2f] m." % MAX_DISTANCE)
    if not 0.0 < args.angle <= MAX_ANGLE:
        raise ValueError("--angle must be in (0, %.0f] deg." % MAX_ANGLE)
    for value in parse_list(args.speeds, "--speeds"):
        if not 0.0 < value <= MAX_SPEED:
            raise ValueError("--speeds: %.3f m/s is outside (0, %.2f]."
                             % (value, MAX_SPEED))
    for value in parse_list(args.accs, "--accs"):
        if not 0.0 < value <= MAX_ACC:
            raise ValueError("--accs: %.2f m/s^2 is outside (0, %.1f]."
                             % (value, MAX_ACC))
    for value in parse_list(args.rot_speeds, "--rot-speeds"):
        if not 0.0 < value <= MAX_ROT_SPEED:
            raise ValueError("--rot-speeds: %.1f deg/s is outside (0, %.0f]."
                             % (value, MAX_ROT_SPEED))
    if not 0.0 < args.rot_acc <= MAX_ROT_ACC:
        raise ValueError("--rot-acc must be in (0, %.0f] deg/s^2." % MAX_ROT_ACC)
    for flag, value in (("--settle", args.settle), ("--hold", args.hold),
                        ("--baseline", args.baseline)):
        if value < 0.0:
            raise ValueError("%s cannot be negative." % flag)
    if not args.rehearse and not args.dry_run and args.mass is None:
        raise ValueError("--mass (grams) is required for a recorded run; it "
                         "goes in the file name and the .mat.")
    plan = plan_moves(args)
    if len(plan) > MAX_MOVES:
        raise ValueError("%d moves is more than the %d /sync can number."
                         % (len(plan), MAX_MOVES))
    return plan


def profile(distance, speed, acc):
    """Peak speed reached and time at it, for a trapezoid move."""
    ramp = speed * speed / acc
    if ramp >= distance:
        return float(np.sqrt(distance * acc)), 0.0
    return speed, (distance - ramp) / speed


def segment(move, args):
    """Length of one profiled segment of a move: m, or deg for rotations."""
    if move["kind"] == KIND_ROTATION:
        return args.angle
    if move["kind"] == KIND_CIRCLE:
        return math.pi * args.distance
    return args.distance


def move_seconds(move, args):
    """Time for the out part of a move (the whole of a square or circle)."""
    peak, cruise = profile(segment(move, args), move["speed"], move["acc"])
    one = 2.0 * peak / move["acc"] + cruise
    return 4.0 * one if move["kind"] == KIND_SQUARE else one


# Rotations are streamed with servoL along a profile computed here: moveL
# ignored the speed given for a pure rotation (2026-12-04 rehearsal: a 15 deg
# turn asked at 10 deg/s took 0.72 s instead of 1.83 s).
SERVO_DT = 1.0 / 125.0
SERVO_LOOKAHEAD = 0.05
SERVO_GAIN = 500
SERVO_TAIL = 0.3       # s holding the end pose so the servo settles on it


def travelled(t, total, speed, acc):
    """Distance (or angle) covered after t seconds of a trapezoid move."""
    peak, cruise = profile(total, speed, acc)
    ramp = peak / acc
    end = 2.0 * ramp + cruise
    if t <= 0.0:
        return 0.0
    if t >= end:
        return total
    if t < ramp:
        return 0.5 * acc * t * t
    if t < ramp + cruise:
        return 0.5 * acc * ramp * ramp + peak * (t - ramp)
    left = end - t
    return total - 0.5 * acc * left * left


def stream_path(rtde_c, pose_at, total, speed, acc):
    """Send pose_at(s) 125 times a second while s follows a trapezoid profile
    from 0 to total, then hold the end pose briefly so the servo settles."""
    peak, cruise = profile(total, speed, acc)
    end = 2.0 * peak / acc + cruise
    steps = int(math.ceil((end + SERVO_TAIL) / SERVO_DT))
    try:
        for step in range(steps + 1):
            period = rtde_c.initPeriod()
            pose = pose_at(travelled(step * SERVO_DT, total, speed, acc))
            rtde_c.servoL(pose, 0.5, 0.5, SERVO_DT, SERVO_LOOKAHEAD, SERVO_GAIN)
            rtde_c.waitPeriod(period)
    finally:
        rtde_c.servoStop(2.0)


def circle_point(start, move, args, s):
    """Position s metres along the circle, which passes through the start point
    and has its centre --distance/2 along +x from it."""
    radius = args.distance / 2.0
    theta = math.pi + move["sign"] * s / radius
    return [start[0] + radius + radius * math.cos(theta),
            start[1] + radius * math.sin(theta), start[2]]


def square_corners(start, move, args):
    """The square's corners in order, starting and ending at the start point:
    +x first (counter-clockwise) or +y first (clockwise), seen from above."""
    d = args.distance
    x, y, z = start
    if move["sign"] > 0:
        return [[x + d, y, z], [x + d, y + d, z], [x, y + d, z], [x, y, z]]
    return [[x, y + d, z], [x + d, y + d, z], [x + d, y, z], [x, y, z]]


def stream_rotation(rtde_c, from_pose, to_pose, speed_deg, acc_deg):
    """Turn the tool about its own point from one pose to another, sending the
    pose 125 times a second so the angular speed and acceleration are exactly
    the ones asked for. The position never changes."""
    r0 = R.from_rotvec(from_pose[3:])
    turn = R.from_rotvec(to_pose[3:]) * r0.inv()
    total = turn.magnitude()
    if total < 1e-9:
        return
    axis = turn.as_rotvec() / total
    stream_path(rtde_c,
                lambda angle: list(from_pose[:3]) + list(
                    (R.from_rotvec(axis * angle) * r0).as_rotvec()),
                total, np.radians(speed_deg), np.radians(acc_deg))


def peak_speed(rows, t_from, t_to, kind):
    """Largest measured TCP speed between two times: mm/s for linear moves,
    deg/s for rotations. None if the recorder has nothing there."""
    if not rows:
        return None
    data = np.array([r for r in rows if t_from <= r[0] <= t_to])
    if data.size == 0:
        return None
    if kind != KIND_ROTATION:
        return float(np.max(np.linalg.norm(data[:, 7:10], axis=1)) * 1e3)
    return float(np.degrees(np.max(np.linalg.norm(data[:, 10:13], axis=1))))


# The pressure answers a speed change some 0.1-0.3 s late (the tap runs
# showed 140-260 ms), so the steady part has to outlast that for the speed-up
# and slow-down responses to show up apart.
MIN_CRUISE = 0.5


def cruise_note(cruise):
    if cruise <= 0.0:
        return "  (never reaches the speed)"
    if cruise < MIN_CRUISE:
        return "  (short steady part: speed-up and slow-down may overlap)"
    return ""


def print_plan(plan, args):
    total = args.baseline
    print("Start point +/- %.0f mm on every axis; rotations +/- %.0f deg about "
          "the TCP." % (args.distance * 1e3, args.angle))
    print("  #   move  speed          acc              peak     cruise")
    for index, move in enumerate(plan):
        if move["kind"] != KIND_ROTATION:
            peak, cruise = profile(segment(move, args), move["speed"], move["acc"])
            extra = ""
            if move["kind"] == KIND_SQUARE:
                extra = "  (each side)"
            elif move["kind"] == KIND_CIRCLE:
                extra = "  (%.2f m/s^2 toward the centre)" % (
                    peak * peak / (args.distance / 2.0))
            print("  %-3d %-5s %5.0f mm/s     %5.2f m/s^2       %5.0f mm/s  %4.2f s%s%s"
                  % (index, move["name"], move["speed"] * 1e3, move["acc"],
                     peak * 1e3, cruise, cruise_note(cruise), extra))
        else:
            peak, cruise = profile(args.angle, move["speed"], move["acc"])
            print("  %-3d %-5s %5.0f deg/s    %5.0f deg/s^2     %5.1f deg/s  %4.2f s%s"
                  % (index, move["name"], move["speed"], move["acc"], peak,
                     cruise, cruise_note(cruise)))
        legs = 1.0 if move["kind"] in (KIND_SQUARE, KIND_CIRCLE) else 2.0
        total += legs * (move_seconds(move, args) + args.hold) + args.settle
    print("%d moves, about %.1f min." % (len(plan), total / 60.0))


def target_pose(start, base_rotation, move, args):
    """The out pose for one move, as [x, y, z, rx, ry, rz]. Raises if it would
    leave the box around the start point."""
    position = np.array(start, dtype=float)
    rotation = base_rotation
    if move["kind"] in (KIND_SQUARE, KIND_CIRCLE):
        # Ends where it starts; check every point it passes through.
        if move["kind"] == KIND_SQUARE:
            points = np.array(square_corners(start, move, args))
        else:
            length = math.pi * args.distance
            points = np.array([circle_point(start, move, args, s)
                               for s in np.linspace(0.0, length, 721)])
        if np.any(np.abs(points - np.asarray(start)) > args.distance + 1e-9):
            raise ValueError("move %s would leave the box around the start point."
                             % move["name"])
        return list(position) + list(rotation.as_rotvec())
    if move["kind"] == KIND_LINEAR:
        position[move["axis"]] += move["sign"] * args.distance
    else:
        # Pre-multiplied: about the base axis, through the TCP.
        turn = np.zeros(3)
        turn[move["axis"]] = move["sign"] * np.radians(args.angle)
        rotation = R.from_rotvec(turn) * base_rotation
    offset = np.abs(position - np.asarray(start))
    if np.any(offset > args.distance + 1e-9):
        raise ValueError("move %s would leave the box around the start point."
                         % move["name"])
    return list(position) + list(rotation.as_rotvec())


def load_start():
    try:
        with open(START_FILE) as handle:
            return np.array(json.load(handle)["start"], dtype=float)
    except (OSError, ValueError, KeyError):
        return None


def save_start(start):
    os.makedirs(os.path.dirname(START_FILE), exist_ok=True)
    with open(START_FILE, "w") as handle:
        json.dump({"start": [float(v) for v in start],
                   "saved": time.strftime("%Y-%m-%d %H:%M:%S")}, handle)
    print("Start point saved to %s." % START_FILE)


class TcpRecorder:
    """Samples the arm's pose and speed from RTDE in the background."""

    def __init__(self, rtde_r, rate=125.0):
        self.rtde_r = rtde_r
        self.period = 1.0 / rate
        self.rows = []
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        next_time = time.monotonic()
        while not self._stop.is_set():
            try:
                row = ([time.time()] + list(self.rtde_r.getActualTCPPose())
                       + list(self.rtde_r.getActualTCPSpeed())
                       + list(self.rtde_r.getTargetTCPSpeed()))
                self.rows.append(row)
            except Exception as exc:
                print("  TCP recorder: %s" % exc)
                return
            next_time += self.period
            time.sleep(max(0.0, next_time - time.monotonic()))

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def array(self):
        return np.array(self.rows) if self.rows else np.zeros((0, 19))


def jog_start(rtde_help, orientation, args, sweep):
    """Jog the cup to the start point with the sweep's jog keys."""
    here = rtde_help.rtde_r.getActualTCPPose()
    saved = load_start()
    guess = saved if saved is not None else np.array(here[:3])
    jog = argparse.Namespace(
        hover_height=0.0, jog_height=0.0, jog_step=0.001, jog_coarse=0.010,
        jog_big=0.100, max_offset=args.jog_range, jog_range=args.jog_range,
        jog_speed=args.jog_speed, jog_acc=args.jog_acc)
    print()
    print("Jog the start point, with NO object on the cup. Pick a spot in clear")
    print("air where an object hanging from the cup has at least %.0f mm free on"
          % (args.distance * 1e3 + 30))
    print("every side and below, and nothing near the arm or cables. The run")
    print("moves %.0f mm along +/-x, +/-y, +/-z from here and tilts %.0f deg."
          % (args.distance * 1e3, args.angle))
    print("(The jog's own text says 'apex': here it means the start point.)")
    start = sweep.jog_to_apex(rtde_help, guess, orientation, jog)
    save_start(start)
    return start


def go_to_start(rtde_help, start, orientation):
    """Up first, across, then down, at approach speed."""
    here = rtde_help.rtde_r.getActualTCPPose()
    high = max(here[2], start[2])
    for point in ([here[0], here[1], high], [start[0], start[1], high], list(start)):
        rtde_help.goToPose(rtde_help.getPoseObj(point, orientation),
                           speed=APPROACH_SPEED, acc=APPROACH_ACC)


def main(args):
    np.set_printoptions(precision=4)
    plan = validate_args(args)
    print_plan(plan, args)
    if args.dry_run:
        return

    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import Int16

    import sphere_sweep_experiment as sweep
    from helperFunction.fileSaveHelper import fileSaveHelp
    from helperFunction.ros2_helpers import call_enable_service
    from helperFunction.rtde_helper import rtdeHelp
    from suction_cup.srv import Enable

    record = not args.rehearse
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("payload_motion_experiment")
    rtde_help = file_help = recorder = None
    logger_client = sync_pub = None
    logging = False
    start = None
    base_rotation = R.from_rotvec(sweep.ROTVEC_DEFAULT)
    orientation = base_rotation.as_quat()
    move_rows = []

    def publish(index, event):
        if sync_pub is not None:
            sync_pub.publish(Int16(data=index * 10 + event))
            rclpy.spin_once(node, timeout_sec=0.0)

    def save(what):
        if recorder is not None:
            recorder.stop()
            args.tcp_trace = recorder.array()
            args.tcp_columns = TCP_COLUMNS
        args.move_table = np.array(move_rows) if move_rows else np.zeros((0, 10))
        args.move_columns = MOVE_COLUMNS
        args.start_point = np.asarray(start if start is not None else [])
        file_help.saveDataParams(
            args, appendTxt="Payload_motion_%sg_%s%s"
            % (("%g" % args.mass).replace(".", "p"), what,
               "_" + args.label if args.label else ""))
        file_help.clearTmpFolder()

    def recover(what):
        """Stop, ease back to the start point, stop logging, save. Deaf to a
        second Ctrl-C, which would abort the recovery with a load on the cup."""
        nonlocal logging
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            if rtde_help is not None:
                try:
                    rtde_help.rtde_c.servoStop(2.0)
                except Exception:
                    pass
                try:
                    rtde_help.rtde_c.stopL(1.0)
                    time.sleep(0.2)
                except Exception as exc:
                    print("  could not stop the current move: %s" % exc)
                if start is not None:
                    try:
                        # Back along a straight line inside the box, rotation
                        # undone, at approach speed.
                        print("  easing back to the start point.")
                        rtde_help.goToPose(
                            rtde_help.getPoseObj(list(start), orientation),
                            speed=APPROACH_SPEED, acc=APPROACH_ACC)
                    except Exception as exc:
                        print("  could not return to the start point: %s" % exc)
            if logging:
                try:
                    call_enable_service(node, logger_client, False)
                    logging = False
                    time.sleep(0.2)
                except Exception as exc:
                    print("  could not stop the data logger: %s" % exc)
            if record and file_help is not None and move_rows:
                try:
                    save(what)
                    print("  partial run saved.")
                except Exception as exc:
                    print("  nothing saved: %s" % exc)
        finally:
            signal.signal(signal.SIGINT, previous)

    try:
        rtde_help = rtdeHelp(125, node=node)
        time.sleep(0.5)
        # Rotations turn about this point. If it is the flange (all zeros) and
        # not the cup lip, a tilt also swings the cup sideways by roughly
        # tool length x sin(angle).
        try:
            tcp = rtde_help.getTCPoffset()
            print("TCP offset on the pendant: %s (m, rad). Rotations pivot about "
                  "this point; a %.0f deg tilt swings a point 150 mm below it "
                  "by about %.0f mm."
                  % (np.round(tcp, 4), args.angle,
                     150.0 * np.sin(np.radians(args.angle))))
        except Exception as exc:
            print("Could not read the TCP offset: %s" % exc)
        if args.jog:
            start = jog_start(rtde_help, orientation, args, sweep)
        else:
            start = load_start()
            if start is None:
                raise RuntimeError("No saved start point (%s). Run once with "
                                   "--jog." % START_FILE)
            print("Saved start point x=%.4f y=%.4f z=%.4f." % tuple(start))
        # Every target checked before the first move, not as it comes up.
        targets = [target_pose(start, base_rotation, move, args) for move in plan]
        home = list(start) + list(base_rotation.as_rotvec())

        if record:
            file_help = fileSaveHelp()
            sync_pub = node.create_publisher(Int16, "sync", 1)
            logger_client = node.create_client(Enable, "data_logging")
            sweep.wait_for_data_logger(node, logger_client)
            call_enable_service(node, logger_client, False)
            time.sleep(1.0)
            file_help.clearTmpFolder()

        print("Moving to the start point.")
        go_to_start(rtde_help, start, orientation)

        if record:
            input("\nTurn the vacuum on, press the %g g object onto the cup until "
                  "it holds, let go, and keep clear. Press <Enter> to start."
                  % args.mass)
            response = call_enable_service(node, logger_client, True)
            if not response.output_file_name.strip():
                raise RuntimeError("The data logger created no CSV files. Check "
                                   "config/TopicsList.txt topics are publishing.")
            logging = True
            recorder = TcpRecorder(rtde_help.rtde_r)
            recorder.start()
            publish(0, EVENT_BASELINE)
            time.sleep(args.baseline)
        else:
            print("\nRehearsal: every move at %.0f mm/s or %.0f deg/s, nothing "
                  "recorded. Watch the space the cup sweeps; keep a hand on the "
                  "e-stop." % (REHEARSE_SPEED * 1e3, REHEARSE_ROT_SPEED))
            input("Press <Enter> to start.")
            # Not saved, only read back to check each move's speed.
            recorder = TcpRecorder(rtde_help.rtde_r)
            recorder.start()

        started = time.monotonic()
        for index, (move, target) in enumerate(zip(plan, targets)):
            speed, acc = move["speed"], move["acc"]
            closed = move["kind"] in (KIND_SQUARE, KIND_CIRCLE)
            if move["kind"] != KIND_ROTATION:
                desc = "%.0f mm/s, %.2f m/s^2" % (speed * 1e3, acc)
            else:
                desc = "%.0f deg/s, %.0f deg/s^2" % (speed, acc)

            def go(to_pose, from_pose):
                if move["kind"] == KIND_LINEAR:
                    rtde_help.rtde_c.moveL(to_pose, speed, acc, False)
                elif move["kind"] == KIND_ROTATION:
                    stream_rotation(rtde_help.rtde_c, from_pose, to_pose, speed, acc)
                elif move["kind"] == KIND_SQUARE:
                    for corner in square_corners(start, move, args):
                        rtde_help.rtde_c.moveL(corner + home[3:], speed, acc, False)
                else:
                    stream_path(rtde_help.rtde_c,
                                lambda s: circle_point(start, move, args, s) + home[3:],
                                math.pi * args.distance, speed, acc)
            if args.step:
                input("  [%d/%d] %s at %s - <Enter> to move"
                      % (index + 1, len(plan), move["name"], desc))
            else:
                print("  [%d/%d] %s at %s (%.0f s in)"
                      % (index + 1, len(plan), move["name"], desc,
                         time.monotonic() - started))
            time.sleep(args.settle)
            row = [index, move["kind"], move["axis"], move["sign"],
                   move["speed"], move["acc"]]
            row.append(time.time())
            publish(index, EVENT_OUT_START)
            go(target, home)
            row.append(time.time())
            publish(index, EVENT_OUT_END)
            # Check the move against its plan: how long it took and how fast
            # the arm actually went. Either far off means the controller did
            # not move as asked - stop and look before recording.
            streamed = move["kind"] in (KIND_ROTATION, KIND_CIRCLE)
            expected = move_seconds(move, args) + (SERVO_TAIL if streamed else 0.0)
            took = row[7] - row[6]
            planned = profile(segment(move, args), speed, acc)[0] * (
                1.0 if move["kind"] == KIND_ROTATION else 1e3)
            time.sleep(0.1)
            measured = peak_speed(recorder.rows if recorder else [], row[6], row[7] + 0.1,
                                  move["kind"])
            unit = "deg/s" if move["kind"] == KIND_ROTATION else "mm/s"
            if measured is not None:
                print("      took %.2f s (plan %.2f s), peak %.1f %s (plan %.1f)"
                      % (took, expected, measured, unit, planned))
            off_time = not 0.75 * expected <= took <= 1.3 * expected + 0.2
            off_speed = measured is not None and not 0.75 * planned <= measured <= 1.25 * planned
            if off_time or off_speed:
                print("  WARNING: %s did not move as planned (see the line above)."
                      % move["name"])
            if closed:
                # Already back at the start: no return leg.
                row += [row[7], row[7]]
            else:
                time.sleep(args.hold)
                row.append(time.time())
                publish(index, EVENT_BACK_START)
                go(home, target)
                row.append(time.time())
                publish(index, EVENT_BACK_END)
            move_rows.append(row)
            time.sleep(args.hold)

        if record:
            publish(len(plan), EVENT_BASELINE)
            time.sleep(args.baseline)
            call_enable_service(node, logger_client, False)
            logging = False
            time.sleep(0.2)
            save("complete")
            print("============ Payload run complete.")
        else:
            print("============ Rehearsal complete.")
        print("The arm stays at the start point. Hold the object, turn the "
              "vacuum off, then send the arm home with go_home.py.")
    except KeyboardInterrupt:
        print("\n============ Interrupted. Recovering; do not press Ctrl-C again.")
        recover("interrupted")
        print("============ Recovered. Hold the object before turning the "
              "vacuum off.")
    except Exception as exc:
        print("\n============ %s: %s" % (type(exc).__name__, exc))
        recover("failed")
        raise
    finally:
        if recorder is not None:
            recorder.stop()
        if rtde_help is not None:
            rtde_help.disconnect()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mass", type=float, default=None,
                        help="object mass in grams; goes in the file name")
    parser.add_argument("--label", type=str, default="",
                        help="extra text for the file name, e.g. can or tall")
    parser.add_argument("--jog", action="store_true",
                        help="jog the start point (no object on) and save it")
    parser.add_argument("--rehearse", action="store_true",
                        help="run every move slowly with nothing recorded, to "
                        "check the space is clear")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and stop; no robot needed")
    parser.add_argument("--step", action="store_true",
                        help="wait for <Enter> before every move")
    parser.add_argument("--moves", type=str, default=",".join(MOVE_NAMES),
                        help="which moves, from %s" % ",".join(MOVE_NAMES))
    parser.add_argument("--distance", type=float, default=0.15,
                        help="length of each linear move (m), max %.2f"
                        % MAX_DISTANCE)
    parser.add_argument("--speeds", type=str, default="0.05,0.10,0.15",
                        help="linear speeds (m/s), max %.2f" % MAX_SPEED)
    parser.add_argument("--accs", type=str, default="0.5,1,2",
                        help="linear accelerations (m/s^2), max %.1f; several "
                        "give an acceleration sweep" % MAX_ACC)
    parser.add_argument("--angle", type=float, default=15.0,
                        help="tilt/twist of each rotation (deg), max %.0f"
                        % MAX_ANGLE)
    parser.add_argument("--rot-speeds", type=str, default="5,10,20",
                        help="rotation speeds (deg/s), max %.0f" % MAX_ROT_SPEED)
    parser.add_argument("--rot-acc", type=float, default=120.0,
                        help="rotation acceleration (deg/s^2), max %.0f"
                        % MAX_ROT_ACC)
    parser.add_argument("--settle", type=float, default=2.0,
                        help="seconds still before each move")
    parser.add_argument("--hold", type=float, default=2.0,
                        help="seconds still after each out and back move")
    parser.add_argument("--baseline", type=float, default=3.0,
                        help="seconds recorded before the first and after the "
                        "last move")
    parser.add_argument("--jog-range", type=float, default=0.30,
                        help="how far the jog may go sideways (m)")
    parser.add_argument("--jog-speed", type=float, default=0.05,
                        help="jog move speed (m/s)")
    parser.add_argument("--jog-acc", type=float, default=0.25,
                        help="jog move acceleration (m/s^2)")
    return parser


if __name__ == "__main__":
    try:
        main(build_parser().parse_args())
    except ValueError as exc:
        sys.exit("Not started: %s" % exc)
