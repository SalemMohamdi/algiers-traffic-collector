"""Collect live traffic for the monitoring points from the Mapbox Directions API.

For each point, Mapbox routes a short trip along its OSM road segment
(from 10 % to 90 % of the segment, in the OSM direction u -> v) with the
driving-traffic profile. It returns the current duration and the typical
duration for that time of week. PostgreSQL computes the speeds and the
delay ratio from them.

Modes:
    --probe    print results for a few points, write nothing
    --verify   test every point, mark it verified or rejected, activate
               the verified ones
    --collect  store one observation per active point for the current slot

Examples:
    python src/collection/mapbox_collector.py --probe --limit 3
    python src/collection/mapbox_collector.py --verify
    python src/collection/mapbox_collector.py --collect
"""

import os
import time
import argparse
import logging

from pathlib import Path
from datetime import datetime, timezone

import requests
import psycopg

from dotenv import load_dotenv
from pyproj import Geod, Transformer
from shapely import wkt
from shapely.geometry import LineString, Point
from shapely.ops import substring, transform


# =====================================
# 1. CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

TOKEN = os.getenv("MAPBOX_ACCESS_TOKEN")

# Part of each segment used as the probe route.
PROBE_START = 0.10
PROBE_END = 0.90

# How far Mapbox's route may lie from our OSM road, in metres.
MAX_MATCH_DISTANCE = float(
    os.getenv("MAPBOX_MAX_MATCH_DISTANCE_M", 40)
)

# Accepted routed length, compared with the OSM probe length.
# Outside this range Mapbox probably took a detour or a U-turn.
MIN_LENGTH_RATIO = 0.7
MAX_LENGTH_RATIO = 1.3

# How far Mapbox may move our start/end points onto its road, in metres.
SNAP_RADIUS = int(os.getenv("MAPBOX_SNAP_RADIUS_M", 30))

# Allowed difference between the road direction and the start/end
# direction of the route, in degrees.
BEARING_TOLERANCE = 45

# Below this relative difference, the current duration is considered
# equal to the typical one (possibly no live data on that road).
SAME_AS_TYPICAL = 0.01

# Length of one time slot. 60 = one reading per point per hour.
SLOT_MINUTES = int(os.getenv("COLLECT_SLOT_MINUTES", 60))

URL = (
    "https://api.mapbox.com/directions/v5/"
    "mapbox/driving-traffic/{coordinates}"
)

# Algiers: UTM zone 31 North, to measure distances in metres.
TO_METRES = Transformer.from_crs(
    "EPSG:4326", "EPSG:32631", always_xy=True
).transform
TO_DEGREES = Transformer.from_crs(
    "EPSG:32631", "EPSG:4326", always_xy=True
).transform
GEOD = Geod(ellps="WGS84")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger("MapboxCollector")


class TrafficError(Exception):
    """This point failed; the others can continue."""


class FatalAPIError(TrafficError):
    """The whole run must stop (bad token, quota)."""


# =====================================
# 2. DATABASE
# =====================================

def connect_db():
    # In the cloud (GitHub Actions + Neon) the whole connection is one
    # secret URL, which also carries sslmode=require.
    url = os.getenv("DATABASE_URL")
    if url:
        return psycopg.connect(url, connect_timeout=20)

    return psycopg.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 5432)),
        dbname=os.getenv("DB_NAME", "algiers_traffic"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.environ["DB_PASSWORD"],
        connect_timeout=10
    )


def load_points(conn, active_only, limit):

    sql = """
        SELECT
            p.point_id,
            p.candidate_id,
            ST_AsText(r.geom)
        FROM traffic.monitoring_points p
        JOIN traffic.road_segments r
            ON r.segment_id = p.segment_id
    """

    if active_only:
        sql += """
        WHERE p.active
          AND p.match_status = 'verified'
        """

    sql += " ORDER BY p.point_id LIMIT %s"

    with conn.cursor() as cur:
        cur.execute(sql, (limit,))
        return cur.fetchall()


# =====================================
# 3. PROBE ROUTE ALONG THE OSM SEGMENT
# =====================================

def bearing(a, b):
    """Compass direction from point a to point b (lon, lat), 0-359."""
    azimuth, _, _ = GEOD.inv(a[0], a[1], b[0], b[1])
    return int(round(azimuth)) % 360


def probe_route(osm_wkt):
    """Start, end and directions of the probe route, plus the OSM part
    it should follow (in metres)."""

    road = transform(TO_METRES, wkt.loads(osm_wkt))

    expected = substring(
        road, PROBE_START, PROBE_END, normalized=True
    )

    if expected.length < 20:
        raise TrafficError("Segment too short to probe")

    def lonlat(fraction):
        point = road.interpolate(fraction, normalized=True)
        return TO_DEGREES(point.x, point.y)

    # A short step along the road gives its direction at each end.
    step = min(0.05, 10 / road.length)

    start = lonlat(PROBE_START)
    end = lonlat(PROBE_END)

    return {
        "start": start,
        "end": end,
        "start_bearing": bearing(start, lonlat(PROBE_START + step)),
        "end_bearing": bearing(lonlat(PROBE_END - step), end),
        "expected": expected
    }


# =====================================
# 4. MAPBOX REQUEST
# =====================================

def fetch_route(session, probe):

    coordinates = "{:.6f},{:.6f};{:.6f},{:.6f}".format(
        *probe["start"], *probe["end"]
    )

    params = {
        "access_token": TOKEN,
        "geometries": "geojson",
        "overview": "full",
        "alternatives": "false",
        "steps": "false",
        "bearings": (
            f"{probe['start_bearing']},{BEARING_TOLERANCE};"
            f"{probe['end_bearing']},{BEARING_TOLERANCE}"
        ),
        "radiuses": f"{SNAP_RADIUS};{SNAP_RADIUS}"
    }

    endpoint = URL.format(coordinates=coordinates)

    for attempt in range(3):

        try:
            response = session.get(
                endpoint, params=params, timeout=(5, 20)
            )

        except requests.RequestException as exc:
            # The exception text contains the URL with the token:
            # only the error type is reported.
            if attempt == 2:
                raise TrafficError(
                    f"Network error ({type(exc).__name__})"
                ) from None

            time.sleep(2 ** attempt)
            continue

        code = response.status_code

        if code == 200:
            try:
                return response.json()
            except ValueError:
                raise TrafficError("Invalid JSON from Mapbox") from None

        if code in (401, 403):
            raise FatalAPIError(
                f"HTTP {code}: check MAPBOX_ACCESS_TOKEN"
            )

        if code == 429 or code >= 500:
            if attempt < 2:
                time.sleep(5 * 2 ** attempt)
                continue

            if code == 429:
                raise FatalAPIError("HTTP 429: Mapbox rate limit")

        message = ""
        try:
            message = response.json().get("message", "")
        except ValueError:
            pass

        raise TrafficError(f"HTTP {code} {message}".strip())

    raise TrafficError("Retries exhausted")


# =====================================
# 5. VALIDATE THE RESPONSE
# =====================================

def positive(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrafficError(f"Missing or invalid {field}")

    if not value > 0:
        raise TrafficError(f"Non-positive {field}")

    return float(value)


def read_route(payload):

    if not isinstance(payload, dict):
        raise TrafficError("Unexpected response")

    if payload.get("code") != "Ok":
        raise TrafficError(
            f"Mapbox: {payload.get('code')} {payload.get('message', '')}"
            .strip()
        )

    routes = payload.get("routes")

    if not isinstance(routes, list) or not routes:
        raise TrafficError("No route returned")

    route = routes[0]

    geometry = route.get("geometry") or {}
    coordinates = geometry.get("coordinates")

    if not isinstance(coordinates, list) or len(coordinates) < 2:
        raise TrafficError("Route geometry missing")

    try:
        line = LineString([(c[0], c[1]) for c in coordinates])
    except (TypeError, IndexError, ValueError):
        raise TrafficError("Invalid route geometry") from None

    return {
        "distance": positive(route.get("distance"), "distance"),
        "duration": positive(route.get("duration"), "duration"),
        "typical": positive(
            route.get("duration_typical"), "duration_typical"
        ),
        "geometry": line
    }


def match_route(route, probe):
    """How closely Mapbox's route follows our OSM segment."""

    routed = transform(TO_METRES, route["geometry"])
    expected = probe["expected"]

    # Largest gap between the two lines, in either direction.
    gap = routed.hausdorff_distance(expected)

    # Starts near our start and ends near our end: not reversed.
    start_gap = Point(routed.coords[0]).distance(
        Point(expected.coords[0])
    )
    end_gap = Point(routed.coords[-1]).distance(
        Point(expected.coords[-1])
    )

    ratio = route["distance"] / expected.length

    matched = (
        gap <= MAX_MATCH_DISTANCE
        and start_gap <= MAX_MATCH_DISTANCE
        and end_gap <= MAX_MATCH_DISTANCE
        and MIN_LENGTH_RATIO <= ratio <= MAX_LENGTH_RATIO
    )

    return matched, round(gap, 1), round(ratio, 2)


# =====================================
# 6. ONE POINT
# =====================================

def process_point(session, point):

    point_id, candidate_id, osm_wkt = point

    probe = probe_route(osm_wkt)
    observed_at = datetime.now(timezone.utc)

    route = read_route(fetch_route(session, probe))

    matched, gap, ratio = match_route(route, probe)

    if not matched:
        status = "route_mismatch"
    elif (
        abs(route["duration"] - route["typical"])
        <= SAME_AS_TYPICAL * route["typical"]
    ):
        status = "same_as_typical"
    else:
        status = "valid"

    return {
        "point_id": point_id,
        "candidate_id": candidate_id,
        "observed_at": observed_at,
        "distance": route["distance"],
        "duration": route["duration"],
        "typical": route["typical"],
        "match_distance": gap,
        "length_ratio": ratio,
        "status": status
    }


def describe(result):
    speed = result["distance"] / result["duration"] * 3.6
    typical = result["distance"] / result["typical"] * 3.6

    return (
        f"{result['candidate_id']:<16} {result['status']:<16} "
        f"{result['distance']:7.0f} m  "
        f"now {result['duration']:6.1f} s ({speed:5.1f} km/h)  "
        f"typical {result['typical']:6.1f} s ({typical:5.1f} km/h)  "
        f"match {result['match_distance']:5.1f} m  "
        f"length x{result['length_ratio']}"
    )


# =====================================
# 7. SAVE
# =====================================

INSERT_OBSERVATION = """
    INSERT INTO traffic.traffic_observations (
        point_id,
        provider,
        observed_at,
        slot_start,
        route_distance_m,
        current_travel_time_s,
        typical_travel_time_s,
        match_distance_m,
        quality_status
    )
    VALUES (%s, 'mapbox', %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (point_id, provider, slot_start)
    DO NOTHING
"""


def current_slot():
    now = datetime.now(timezone.utc)
    minute = now.minute - now.minute % SLOT_MINUTES

    return now.replace(minute=minute, second=0, microsecond=0)


# =====================================
# 8. MAIN PROGRAM
# =====================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect Mapbox traffic for the monitoring points."
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true",
                      help="print results, write nothing")
    mode.add_argument("--verify", action="store_true",
                      help="mark points verified/rejected")
    mode.add_argument("--collect", action="store_true",
                      help="store observations for active points")

    parser.add_argument("--limit", type=int, default=None,
                        help="maximum number of points")

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    if args.probe and args.limit is None:
        args.limit = 3

    if not 1 <= SLOT_MINUTES <= 60 or 60 % SLOT_MINUTES:
        parser.error("COLLECT_SLOT_MINUTES must divide 60")

    return args


def main():

    args = parse_args()

    if not TOKEN:
        raise SystemExit(
            "MAPBOX_ACCESS_TOKEN is missing from .env"
        )

    slot = current_slot()

    results = []
    errors = 0
    stopped = False

    with connect_db() as conn:

        if args.collect:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT traffic.ensure_month_partitions(2)"
                )
            conn.commit()

        points = load_points(
            conn, active_only=args.collect, limit=args.limit
        )

        if not points:
            print(
                "No eligible monitoring points."
                + (" Run --verify first." if args.collect else "")
            )
            return

        run_id = None

        # A late or repeated trigger must not spend Mapbox requests on a
        # slot that is already complete.
        if args.collect:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT count(*) FROM traffic.traffic_observations
                    WHERE provider = 'mapbox' AND slot_start = %s
                      AND point_id = ANY(%s)
                """, (slot, [p[0] for p in points]))
                done = cur.fetchone()[0]

            if done >= len(points):
                print(
                    f"Slot {slot.isoformat()} already collected "
                    f"({done} readings): nothing to do."
                )
                return

        if args.collect:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO traffic.collection_runs (provider, status)
                    VALUES ('mapbox', 'running')
                    RETURNING run_id
                """)
                run_id = cur.fetchone()[0]
            conn.commit()

        with requests.Session() as session:

            for point in points:
                try:
                    result = process_point(session, point)
                    results.append(result)
                    log.info(describe(result))

                except FatalAPIError as exc:
                    log.error("Stopping: %s", exc)
                    stopped = True
                    break

                except TrafficError as exc:
                    errors += 1
                    log.warning("%s | %s", point[1], exc)

                    if args.verify:
                        results.append({
                            "point_id": point[0],
                            "candidate_id": point[1],
                            "status": "error",
                            "error": str(exc)
                        })

                except Exception:
                    log.exception("Unexpected error at %s", point[1])
                    stopped = True
                    break

        stored = [
            r for r in results
            if r["status"] in ("valid", "same_as_typical")
        ]

        if args.collect:
            with conn.cursor() as cur:
                cur.executemany(INSERT_OBSERVATION, [
                    (
                        r["point_id"], r["observed_at"], slot,
                        r["distance"], r["duration"], r["typical"],
                        r["match_distance"], r["status"]
                    )
                    for r in stored
                ])
                inserted = max(cur.rowcount, 0) if stored else 0

                attempted = len(results) + errors

                if stopped and not stored:
                    run_status = "failed"
                elif stopped or len(stored) < attempted:
                    run_status = "partial"
                else:
                    run_status = "completed"

                cur.execute("""
                    UPDATE traffic.collection_runs
                    SET finished_at = now(),
                        status = %s,
                        attempted_count = %s,
                        success_count = %s
                    WHERE run_id = %s
                """, (run_status, attempted, len(stored), run_id))

            conn.commit()

        if args.verify and not stopped:
            # Only a definite answer changes a point: a matching route
            # verifies it, a wrong route or "no route" rejects it.
            # Network errors leave it as it was.
            verdicts = []

            for r in results:
                if r["status"] in ("valid", "same_as_typical"):
                    verdicts.append(("verified", True, r["point_id"]))
                elif r["status"] == "route_mismatch" or (
                    r["status"] == "error"
                    and r["error"].startswith("Mapbox: No")
                ):
                    verdicts.append(("rejected", False, r["point_id"]))

            with conn.cursor() as cur:
                cur.executemany("""
                    UPDATE traffic.monitoring_points
                    SET match_status = %s, active = %s
                    WHERE point_id = %s
                """, verdicts)
            conn.commit()

    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    mode = "PROBE" if args.probe else "VERIFY" if args.verify else "COLLECT"

    print("\n========== SUMMARY ==========")
    print("Mode:", mode)
    print("Slot (UTC):", slot.isoformat())
    print("Points tried:", len(points) if not stopped else "stopped early")
    for status, count in sorted(counts.items()):
        print(f"  {status}: {count}")
    print("Errors:", errors)
    if args.collect:
        print("Inserted:", inserted)
    print("=============================")


if __name__ == "__main__":
    main()
