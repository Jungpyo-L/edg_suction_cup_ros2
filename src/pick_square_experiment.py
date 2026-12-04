#!/usr/bin/env python3
"""Pick an object up off the table, carry it round a square (or a circle), set
it back down, then the same path the other way - at several accelerations.

You jog the cup down onto the object once (the pick point is saved), switch the
vacuum on, and the script does the rest. For each acceleration in --accs:

    settle on the table -> lift --lift -> square counter-clockwise (seen from
    above) -> lower onto the table -> settle -> lift -> square clockwise ->
    lower

The square has side --side, lies in the horizontal plane --lift above the pick
point, starts and ends above it, and runs toward +x and +y from there. It stops
at each corner (moveL per side) at --speed and the given acceleration.
--shape circle runs instead one horizontal circle of diameter --side through
the point above the pick point, centred --side/2 toward +x (so it reaches x 0
to +side, y -side/2 to +side/2), at constant --speed between a speed-up and a
slow-down at the given acceleration, streamed with servoL. --shape both does
the square pair then the circle pair at each acceleration. Lifts and lowers
are slow. Every point is checked before the arm moves.

    ros2 run suction_cup pick_square_experiment.py --jog --rehearse
    ros2 run suction_cup pick_square_experiment.py --mass 400
    ros2 run suction_cup pick_square_experiment.py --mass 400 --shape circle
    ros2 run suction_cup pick_square_experiment.py --mass 400 --dry-run

--rehearse runs the whole sequence slowly with no object and nothing recorded.

The .mat is laid out like payload_motion_experiment.py's, so
ml/plot_payload_motion.py plots it (figures sq+ and sq-): move_table has one
row per path (kind 2 square / 3 circle, its start and end as the out times),
tcp_trace is the arm's pose and speed, and pick_table adds each path's lift and
lower times. Figures sq+/sq- and ci+/ci-.
/sync: move*10 + 5 lift starts, 6 lifted, 1 path starts, 2 path ends,
7 lowering starts, 8 set down; 0 baseline.
"""

import argparse
import json
import os
import signal
import sys
import time

import numpy as np

import payload_motion_experiment as pm

PICK_FILE = os.path.expanduser("~/.ros/suction_cup_pick_point.json")

EVENT_LIFT_START = 5
EVENT_LIFTED = 6
EVENT_LOWER_START = 7
EVENT_SET_DOWN = 8

MAX_SIDE = 0.15
MAX_LIFT = 0.15
LIFT_SPEED = 0.05      # m/s, lifting and lowering with the object on
LIFT_ACC = 0.25
SET_DOWN_SPEED = 0.02  # last part of the lower, so the object lands gently
SET_DOWN_LAST = 0.010  # m
SHAPES = {"square": ("sq",), "circle": ("ci",), "both": ("sq", "ci")}
PICK_COLUMNS = ("index, kind (2 square, 3 circle), sign (+1 counter-clockwise, "
                "-1 clockwise), acc, "
                "t_lift_start, t_lifted, t_path_start, t_path_end, "
                "t_lower_start, t_set_down")


def plan(args):
    """(shape, sign, speed, acc) in run order: per acceleration, each shape
    counter-clockwise then clockwise."""
    shapes = SHAPES[args.shape]
    if args.rehearse:
        return [(shape, sign, pm.REHEARSE_SPEED, pm.REHEARSE_ACC)
                for shape in shapes for sign in (1.0, -1.0)]
    accs = pm.parse_list(args.accs, "--accs")
    return [(shape, sign, args.speed, acc) for acc in accs
            for shape in shapes for sign in (1.0, -1.0)]


def validate(args):
    if not 0.0 < args.side <= MAX_SIDE:
        raise ValueError("--side must be in (0, %.2f] m." % MAX_SIDE)
    if not 0.0 < args.lift <= MAX_LIFT:
        raise ValueError("--lift must be in (0, %.2f] m." % MAX_LIFT)
    if not 0.0 < args.speed <= pm.MAX_SPEED:
        raise ValueError("--speed must be in (0, %.2f] m/s." % pm.MAX_SPEED)
    for acc in pm.parse_list(args.accs, "--accs"):
        if not 0.0 < acc <= pm.MAX_ACC:
            raise ValueError("--accs: %.2f m/s^2 is outside (0, %.1f]."
                             % (acc, pm.MAX_ACC))
    if not args.rehearse and not args.dry_run and args.mass is None:
        raise ValueError("--mass (grams) is required for a recorded run.")
    return plan(args)


def corners(above, sign, side):
    """Square corners from the point above the pick point, back to it."""
    move = {"sign": sign}
    return pm.square_corners(list(above), move, argparse.Namespace(distance=side))


def side_seconds(side, speed, acc):
    peak, cruise = pm.profile(side, speed, acc)
    return 2.0 * peak / acc + cruise


def path_length(shape, side):
    """Length of one profiled segment: a square side, or the whole circle."""
    return side if shape == "sq" else np.pi * side


def path_seconds(shape, side, speed, acc):
    if shape == "sq":
        return 4.0 * side_seconds(side, speed, acc)
    return side_seconds(np.pi * side, speed, acc) + pm.SERVO_TAIL


def circle_points(above, sign, side, count=721):
    move = {"sign": sign}
    ns = argparse.Namespace(distance=side)
    return [pm.circle_point(list(above), move, ns, s)
            for s in np.linspace(0.0, np.pi * side, count)]


def print_plan(steps, args):
    total = 0.0
    lift_s = args.lift / LIFT_SPEED + 1.0
    print("Pick point, lift %.0f mm; square of side %.0f mm toward +x/+y, circle "
          "%.0f mm across toward +x." % (args.lift * 1e3, args.side * 1e3,
                                          args.side * 1e3))
    for index, (shape, sign, speed, acc) in enumerate(steps):
        peak, cruise = pm.profile(path_length(shape, args.side), speed, acc)
        what = ("per side" if shape == "sq" else
                "round the circle, %.2f m/s^2 toward the centre"
                % (peak * peak / (args.side / 2.0)))
        print("  %-2d %s%s  %3.0f mm/s  %.2f m/s^2   peak %3.0f mm/s, %.2f s steady "
              "%s%s" % (index, shape, "+" if sign > 0 else "-", speed * 1e3, acc,
                        peak * 1e3, cruise, what, pm.cruise_note(cruise)))
        total += (args.settle + 2 * lift_s + 2 * args.hold
                  + path_seconds(shape, args.side, speed, acc))
    print("%d paths, about %.1f min." % (len(steps), total / 60.0))


def load_pick():
    try:
        with open(PICK_FILE) as handle:
            return np.array(json.load(handle)["pick"], dtype=float)
    except (OSError, ValueError, KeyError):
        return None


def save_pick(pick):
    os.makedirs(os.path.dirname(PICK_FILE), exist_ok=True)
    with open(PICK_FILE, "w") as handle:
        json.dump({"pick": [float(v) for v in pick],
                   "saved": time.strftime("%Y-%m-%d %H:%M:%S")}, handle)
    print("Pick point saved to %s." % PICK_FILE)


def main(args):
    np.set_printoptions(precision=4)
    steps = validate(args)
    print_plan(steps, args)
    if args.dry_run:
        return

    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from scipy.spatial.transform import Rotation as R
    from std_msgs.msg import Int16

    import sphere_sweep_experiment as sweep
    from helperFunction.fileSaveHelper import fileSaveHelp
    from helperFunction.ros2_helpers import call_enable_service
    from helperFunction.rtde_helper import rtdeHelp
    from suction_cup.srv import Enable

    record = not args.rehearse
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("pick_square_experiment")
    rtde_help = file_help = recorder = None
    logger_client = sync_pub = None
    logging = False
    pick = None
    orientation = R.from_rotvec(sweep.ROTVEC_DEFAULT).as_quat()
    rotvec = list(sweep.ROTVEC_DEFAULT)
    move_rows, pick_rows = [], []

    def publish(index, event):
        if sync_pub is not None:
            sync_pub.publish(Int16(data=index * 10 + event))
            rclpy.spin_once(node, timeout_sec=0.0)

    def move_to(point, speed, acc):
        rtde_help.rtde_c.moveL(list(point) + rotvec, speed, acc, False)

    def set_down():
        """Down to just above the pick point, then the last bit slowly."""
        move_to(pick + [0, 0, SET_DOWN_LAST], LIFT_SPEED, LIFT_ACC)
        move_to(pick, SET_DOWN_SPEED, LIFT_ACC)

    def save(what):
        if recorder is not None:
            recorder.stop()
            args.tcp_trace = recorder.array()
            args.tcp_columns = pm.TCP_COLUMNS
        args.move_table = np.array(move_rows) if move_rows else np.zeros((0, 10))
        args.move_columns = pm.MOVE_COLUMNS
        args.pick_table = np.array(pick_rows) if pick_rows else np.zeros((0, 10))
        args.pick_columns = PICK_COLUMNS
        args.pick_point = np.asarray(pick if pick is not None else [])
        file_help.saveDataParams(
            args, appendTxt="Pick_square_%sg_%s%s"
            % (("%g" % args.mass).replace(".", "p"), what,
               "_" + args.label if args.label else ""))
        file_help.clearTmpFolder()

    def recover(what):
        """Stop, come back above the pick point, set the object down, stop
        logging and save. Deaf to a second Ctrl-C."""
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
                if pick is not None:
                    try:
                        here = rtde_help.rtde_r.getActualTCPPose()
                        if here[2] > pick[2] + 0.002:
                            # Across at the current height (inside the path's
                            # plane), then down onto the table.
                            print("  setting the object back down at the pick point.")
                            move_to([pick[0], pick[1], here[2]], LIFT_SPEED, LIFT_ACC)
                            set_down()
                    except Exception as exc:
                        print("  could not set the object down: %s" % exc)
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
        if args.jog:
            saved = load_pick()
            here = rtde_help.rtde_r.getActualTCPPose()
            guess = saved if saved is not None else np.array(here[:3])
            jog = argparse.Namespace(
                hover_height=0.0, jog_height=0.0, jog_step=0.001, jog_coarse=0.010,
                jog_big=0.100, max_offset=args.jog_range, jog_range=args.jog_range,
                jog_speed=args.jog_speed, jog_acc=args.jog_acc)
            print()
            print("Jog the cup down onto the object's sealing face (vacuum off),")
            print("centred, just touching. The path then runs %.0f mm toward +x"
                  % (args.side * 1e3))
            print("and from %.0f mm toward -y to %.0f mm toward +y, %.0f mm up: keep"
                  % (args.side / 2e-3 if args.shape != "square" else 0.0,
                     args.side * 1e3, args.lift * 1e3))
            print("that area clear.")
            print("(The jog's own text says 'apex': here it means the pick point.)")
            pick = sweep.jog_to_apex(rtde_help, guess, orientation, jog)
            save_pick(pick)
        else:
            pick = load_pick()
            if pick is None:
                raise RuntimeError("No saved pick point (%s). Run once with --jog."
                                   % PICK_FILE)
            print("Saved pick point x=%.4f y=%.4f z=%.4f." % tuple(pick))
        pick = np.asarray(pick, dtype=float)
        above = pick + [0.0, 0.0, args.lift]
        for shape, sign, _, _ in steps:
            points = (corners(above, sign, args.side) if shape == "sq"
                      else circle_points(above, sign, args.side))
            for point in points:
                offset = np.asarray(point) - pick
                low = -args.side / 2.0 if shape == "ci" else 0.0
                if (offset[0] < -1e-9 or offset[0] > args.side + 1e-9
                        or offset[1] < low - 1e-9 or offset[1] > args.side + 1e-9
                        or abs(offset[2] - args.lift) > 1e-9):
                    raise ValueError("a %s point falls outside the planned area"
                                     % ("square" if shape == "sq" else "circle"))

        if record:
            file_help = fileSaveHelp()
            sync_pub = node.create_publisher(Int16, "sync", 1)
            logger_client = node.create_client(Enable, "data_logging")
            sweep.wait_for_data_logger(node, logger_client)
            call_enable_service(node, logger_client, False)
            time.sleep(1.0)
            file_help.clearTmpFolder()

        here = rtde_help.rtde_r.getActualTCPPose()
        if np.linalg.norm(np.asarray(here[:3]) - pick) > 0.002:
            # Approach from above, never sideways at table height.
            print("Moving above the pick point, then down onto it.")
            high = max(here[2], above[2])
            move_to([here[0], here[1], high], pm.APPROACH_SPEED, pm.APPROACH_ACC)
            move_to([pick[0], pick[1], high], pm.APPROACH_SPEED, pm.APPROACH_ACC)
            set_down()

        if record:
            input("\nCup on the %g g object. Turn the vacuum on, wait for the seal, "
                  "keep clear, press <Enter> to start." % args.mass)
            response = call_enable_service(node, logger_client, True)
            if not response.output_file_name.strip():
                raise RuntimeError("The data logger created no CSV files. Check "
                                   "config/TopicsList.txt topics are publishing.")
            logging = True
            publish(0, pm.EVENT_BASELINE)
        else:
            print("\nRehearsal: no object, nothing recorded, paths at %.0f mm/s. "
                  "Watch the space; hand on the e-stop." % (pm.REHEARSE_SPEED * 1e3))
            input("Press <Enter> to start.")
        recorder = pm.TcpRecorder(rtde_help.rtde_r)
        recorder.start()

        started = time.monotonic()
        for index, (shape, sign, speed, acc) in enumerate(steps):
            name = shape + ("+" if sign > 0 else "-")
            print("  [%d/%d] %s at %.0f mm/s, %.1f m/s^2 (%.0f s in)"
                  % (index + 1, len(steps), name, speed * 1e3, acc,
                     time.monotonic() - started))
            time.sleep(args.settle)
            times = [time.time()]
            publish(index, EVENT_LIFT_START)
            move_to(above, LIFT_SPEED, LIFT_ACC)
            times.append(time.time())
            publish(index, EVENT_LIFTED)
            time.sleep(args.hold)
            times.append(time.time())
            publish(index, pm.EVENT_OUT_START)
            if shape == "sq":
                for point in corners(above, sign, args.side):
                    move_to(point, speed, acc)
            else:
                move = {"sign": sign}
                ns = argparse.Namespace(distance=args.side)
                pm.stream_path(rtde_help.rtde_c,
                               lambda s: pm.circle_point(list(above), move, ns, s) + rotvec,
                               np.pi * args.side, speed, acc)
            times.append(time.time())
            publish(index, pm.EVENT_OUT_END)
            expected = path_seconds(shape, args.side, speed, acc)
            took = times[3] - times[2]
            time.sleep(0.1)
            peak = pm.peak_speed(recorder.rows, times[2], times[3] + 0.1, 0)
            planned = pm.profile(path_length(shape, args.side), speed, acc)[0] * 1e3
            print("      %s took %.2f s (plan %.2f s), peak %.0f mm/s (plan %.0f)"
                  % (name, took, expected, peak if peak is not None else float("nan"),
                     planned))
            if (not 0.75 * expected <= took <= 1.3 * expected + 0.3
                    or (peak is not None and not 0.75 * planned <= peak <= 1.25 * planned)):
                print("  WARNING: %s did not move as planned (see the line above)." % name)
            time.sleep(args.hold)
            times.append(time.time())
            publish(index, EVENT_LOWER_START)
            set_down()
            times.append(time.time())
            publish(index, EVENT_SET_DOWN)
            kind = pm.KIND_SQUARE if shape == "sq" else pm.KIND_CIRCLE
            move_rows.append([index, kind, 2, sign, speed, acc,
                              times[2], times[3], times[3], times[3]])
            pick_rows.append([index, kind, sign, acc] + times)

        time.sleep(args.settle)
        if record:
            publish(len(steps), pm.EVENT_BASELINE)
            call_enable_service(node, logger_client, False)
            logging = False
            time.sleep(0.2)
            save("complete")
            print("============ Pick-and-move run complete.")
        else:
            print("============ Rehearsal complete.")
        print("The cup is on the object at the pick point. Turn the vacuum off, "
              "then go_home.py lifts the cup clear.")
    except KeyboardInterrupt:
        print("\n============ Interrupted. Recovering; do not press Ctrl-C again.")
        recover("interrupted")
        print("============ Recovered.")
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
                        help="extra text for the file name")
    parser.add_argument("--jog", action="store_true",
                        help="jog the cup down onto the object and save the pick point")
    parser.add_argument("--rehearse", action="store_true",
                        help="whole sequence slowly, no object, nothing recorded")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and stop; no robot needed")
    parser.add_argument("--shape", choices=sorted(SHAPES), default="square",
                        help="square, circle, or both (square pair then circle "
                        "pair at each acceleration)")
    parser.add_argument("--speed", type=float, default=0.10,
                        help="path speed (m/s)")
    parser.add_argument("--accs", type=str, default="1,2,3",
                        help="accelerations (m/s^2), one + and - path each")
    parser.add_argument("--side", type=float, default=0.15,
                        help="square side and circle diameter (m), max %.2f"
                        % MAX_SIDE)
    parser.add_argument("--lift", type=float, default=0.05,
                        help="how high to lift the object off the table (m)")
    parser.add_argument("--settle", type=float, default=3.0,
                        help="seconds on the table before each lift")
    parser.add_argument("--hold", type=float, default=1.5,
                        help="seconds still after lifting and after the square")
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
