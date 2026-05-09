"""IntervalMap: map half-open intervals [start, end) to values.

Pure standard library Python 3.11. Run ``python interval_map.py`` to execute
the bundled unit tests.
"""
from __future__ import annotations

import datetime
import random
import unittest
from bisect import bisect_left, bisect_right
from typing import Any


class IntervalMap:
    """A map from half-open intervals ``[start, end)`` to values.

    The internal representation is a sorted list of disjoint, non-adjacent
    (when sharing a value) tuples ``(start, end, value)``.  Segments whose
    value equals ``default`` are never stored.

    The implementation only relies on the ``<``, ``<=`` and ``==`` operators
    on the keys, so it works with any totally ordered comparable type
    (``int``, ``float``, ``str``, :class:`datetime.date`, ...).  No
    ``+1``/``-1`` or sentinel infinities are used.
    """

    __slots__ = ("_default", "_segs")

    def __init__(self, default: Any = None) -> None:
        self._default = default
        self._segs: list[tuple] = []

    @property
    def default(self) -> Any:
        return self._default

    # ------------------------------------------------------------------ get
    def get(self, x: Any) -> Any:
        """Return the value at point ``x`` (or ``default`` if uncovered)."""
        segs = self._segs
        # Largest index whose start is <= x.
        idx = bisect_right(segs, x, key=lambda s: s[0]) - 1
        if idx >= 0:
            s, e, v = segs[idx]
            if x < e:  # s <= x by construction, so s <= x < e -> contained
                return v
        return self._default

    # --------------------------------------------------------------- assign
    def assign(self, start: Any, end: Any, value: Any) -> None:
        """Assign ``value`` to all points in ``[start, end)``.

        If ``start >= end`` this is a no-op.  Existing overlapping segments
        are split / removed as needed and adjacent segments sharing the
        new value are merged.  Segments equal to ``default`` are never
        stored, so this method also acts as :meth:`delete` when
        ``value == default``.
        """
        if not (start < end):
            return

        segs = self._segs

        # Find ``lo``: the index of the first segment that overlaps the
        # range ``[start, end)``.  ``bisect_left`` on starts gives the
        # first segment with ``start >= start``; the segment just before it
        # may still overlap if its ``end`` extends past ``start``.
        lo = bisect_left(segs, start, key=lambda s: s[0])
        if lo > 0 and segs[lo - 1][1] > start:
            lo -= 1

        # ``hi``: the first index with ``segs[hi].start >= end``.  Any
        # segment with start exactly equal to ``end`` does NOT overlap
        # because intervals are half-open.
        hi = bisect_left(segs, end, key=lambda s: s[0])

        pieces: list[tuple] = []

        # Optional left fragment from the leftmost overlapping segment.
        if lo < hi:
            ls, le, lv = segs[lo]
            if ls < start:
                pieces.append((ls, start, lv))

        # The new segment itself (only if it is not the default value).
        if value != self._default:
            pieces.append((start, end, value))

        # Optional right fragment from the rightmost overlapping segment.
        if lo < hi:
            rs, re_, rv = segs[hi - 1]
            if re_ > end:
                pieces.append((end, re_, rv))

        # Merge adjacent pieces sharing the same value (e.g. when
        # re-assigning the same value to a slice already holding it).
        merged: list[tuple] = []
        for p in pieces:
            if merged and merged[-1][1] == p[0] and merged[-1][2] == p[2]:
                merged[-1] = (merged[-1][0], p[1], p[2])
            else:
                merged.append(p)

        # Try to merge the leftmost piece with the segment at ``lo - 1``.
        if merged and lo > 0:
            ls, le, lv = segs[lo - 1]
            ps, pe, pv = merged[0]
            if le == ps and lv == pv:
                merged[0] = (ls, pe, pv)
                lo -= 1

        # Try to merge the rightmost piece with the segment at ``hi``.
        if merged and hi < len(segs):
            rs, re_, rv = segs[hi]
            ps, pe, pv = merged[-1]
            if pe == rs and pv == rv:
                merged[-1] = (ps, re_, pv)
                hi += 1

        segs[lo:hi] = merged

    # --------------------------------------------------------------- delete
    def delete(self, start: Any, end: Any) -> None:
        """Equivalent to ``assign(start, end, default)``."""
        self.assign(start, end, self._default)

    # ------------------------------------------------------------- segments
    def segments(self) -> list[tuple]:
        """Return a sorted list of ``(start, end, value)`` tuples."""
        return [tuple(s) for s in self._segs]

    # ------------------------------------------------------ invariant check
    def _check_invariants(self) -> None:
        """Assert all internal invariants of the data structure."""
        for i, seg in enumerate(self._segs):
            assert len(seg) == 3, f"segment {i} is malformed: {seg!r}"
            s, e, v = seg
            assert s < e, f"segment {i} has start ({s!r}) >= end ({e!r})"
            assert v != self._default, (
                f"segment {i} stores the default value {v!r}"
            )
            if i > 0:
                ps, pe, pv = self._segs[i - 1]
                assert ps < s, (
                    f"segments {i - 1} and {i} not strictly sorted by start: "
                    f"{ps!r} >= {s!r}"
                )
                assert pe <= s, (
                    f"segments {i - 1} and {i} overlap: {pe!r} > {s!r}"
                )
                if pe == s:
                    assert pv != v, (
                        f"adjacent segments {i - 1} and {i} share value {v!r}"
                    )
        # ``segments()`` must reflect the internal representation exactly.
        assert self.segments() == [tuple(s) for s in self._segs]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class IntervalMapTests(unittest.TestCase):
    """Hand-written unit tests for IntervalMap (>= 18 cases)."""

    def _check(self, m: IntervalMap) -> None:
        m._check_invariants()

    # 1
    def test_assign_into_empty(self):
        m = IntervalMap(default="D")
        m.assign(1, 5, "A")
        self.assertEqual(m.segments(), [(1, 5, "A")])
        self.assertEqual(m.get(0), "D")
        self.assertEqual(m.get(1), "A")
        self.assertEqual(m.get(4), "A")
        self.assertEqual(m.get(5), "D")
        self._check(m)

    # 2
    def test_overwrite_middle(self):
        m = IntervalMap(default="D")
        m.assign(1, 10, "A")
        m.assign(3, 7, "B")
        self.assertEqual(
            m.segments(), [(1, 3, "A"), (3, 7, "B"), (7, 10, "A")]
        )
        self._check(m)

    # 3
    def test_overwrite_extends_left(self):
        m = IntervalMap(default="D")
        m.assign(5, 10, "A")
        m.assign(2, 7, "B")
        self.assertEqual(m.segments(), [(2, 7, "B"), (7, 10, "A")])
        self._check(m)

    # 4
    def test_overwrite_extends_right(self):
        m = IntervalMap(default="D")
        m.assign(2, 7, "A")
        m.assign(5, 10, "B")
        self.assertEqual(m.segments(), [(2, 5, "A"), (5, 10, "B")])
        self._check(m)

    # 5
    def test_assign_default_deletes(self):
        m = IntervalMap(default="D")
        m.assign(1, 10, "A")
        m.assign(3, 7, "D")
        self.assertEqual(m.segments(), [(1, 3, "A"), (7, 10, "A")])
        self._check(m)

    # 6
    def test_delete_method(self):
        m = IntervalMap(default="D")
        m.assign(1, 10, "A")
        m.delete(3, 7)
        self.assertEqual(m.segments(), [(1, 3, "A"), (7, 10, "A")])
        self._check(m)

    # 7
    def test_merge_with_left(self):
        m = IntervalMap(default="D")
        m.assign(1, 5, "A")
        m.assign(5, 10, "A")
        self.assertEqual(m.segments(), [(1, 10, "A")])
        self._check(m)

    # 8
    def test_merge_with_right(self):
        m = IntervalMap(default="D")
        m.assign(5, 10, "A")
        m.assign(1, 5, "A")
        self.assertEqual(m.segments(), [(1, 10, "A")])
        self._check(m)

    # 9
    def test_merge_both_sides(self):
        m = IntervalMap(default="D")
        m.assign(1, 3, "A")
        m.assign(7, 10, "A")
        m.assign(3, 7, "A")
        self.assertEqual(m.segments(), [(1, 10, "A")])
        self._check(m)

    # 10
    def test_nested_overwrite_required_example(self):
        m = IntervalMap(default="D")
        m.assign(1, 10, "A")
        m.assign(3, 7, "B")
        m.assign(4, 6, "A")
        self.assertEqual(
            m.segments(),
            [
                (1, 3, "A"),
                (3, 4, "B"),
                (4, 6, "A"),
                (6, 7, "B"),
                (7, 10, "A"),
            ],
        )
        self._check(m)
        m.assign(3, 7, "A")
        self.assertEqual(m.segments(), [(1, 10, "A")])
        self._check(m)
        m.assign(2, 8, "D")
        self.assertEqual(m.segments(), [(1, 2, "A"), (8, 10, "A")])
        self._check(m)

    # 11
    def test_noop_when_start_ge_end(self):
        m = IntervalMap(default="D")
        m.assign(5, 10, "A")
        before = m.segments()
        m.assign(7, 7, "B")
        self.assertEqual(m.segments(), before)
        m.assign(8, 6, "B")
        self.assertEqual(m.segments(), before)
        m.delete(5, 5)
        self.assertEqual(m.segments(), before)
        m.delete(20, 10)
        self.assertEqual(m.segments(), before)
        self._check(m)

    # 12
    def test_string_keys_required_example(self):
        m = IntervalMap(default="-")
        m.assign("apple", "mango", "fruit")
        m.assign("banana", "kiwi", "yellow")
        self.assertEqual(m.get("banana"), "yellow")
        self.assertEqual(m.get("lemon"), "fruit")
        self.assertEqual(m.get("mango"), "-")
        self.assertEqual(m.get("apple"), "fruit")
        self.assertEqual(m.get("aardvark"), "-")
        self._check(m)

    # 13
    def test_date_keys(self):
        d = datetime.date
        m = IntervalMap(default="off")
        m.assign(d(2020, 1, 1), d(2021, 1, 1), "year2020")
        m.assign(d(2020, 6, 1), d(2020, 9, 1), "summer")
        self.assertEqual(m.get(d(2020, 1, 15)), "year2020")
        self.assertEqual(m.get(d(2020, 7, 4)), "summer")
        self.assertEqual(m.get(d(2020, 9, 1)), "year2020")
        self.assertEqual(m.get(d(2021, 1, 1)), "off")
        self.assertEqual(m.get(d(2019, 12, 31)), "off")
        self.assertEqual(
            m.segments(),
            [
                (d(2020, 1, 1), d(2020, 6, 1), "year2020"),
                (d(2020, 6, 1), d(2020, 9, 1), "summer"),
                (d(2020, 9, 1), d(2021, 1, 1), "year2020"),
            ],
        )
        self._check(m)

    # 14
    def test_float_keys(self):
        m = IntervalMap(default=0.0)
        m.assign(1.0, 2.5, 1.5)
        m.assign(2.0, 3.0, 2.5)
        self.assertEqual(m.get(1.0), 1.5)
        self.assertEqual(m.get(1.999), 1.5)
        self.assertEqual(m.get(2.0), 2.5)
        self.assertEqual(m.get(2.999), 2.5)
        self.assertEqual(m.get(3.0), 0.0)
        self.assertEqual(m.get(0.5), 0.0)
        self._check(m)

    # 15
    def test_fragment_then_normalize(self):
        m = IntervalMap(default="D")
        m.assign(0, 2, "A")
        m.assign(2, 4, "B")
        m.assign(4, 6, "A")
        m.assign(6, 8, "B")
        m.assign(8, 10, "A")
        self.assertEqual(len(m.segments()), 5)
        self._check(m)
        m.assign(0, 10, "X")
        self.assertEqual(m.segments(), [(0, 10, "X")])
        self._check(m)
        m.assign(0, 10, "D")
        self.assertEqual(m.segments(), [])
        self._check(m)

    # 16
    def test_get_at_boundaries(self):
        m = IntervalMap(default="D")
        m.assign(3, 7, "A")
        self.assertEqual(m.get(2), "D")
        self.assertEqual(m.get(3), "A")  # start is included
        self.assertEqual(m.get(6), "A")
        self.assertEqual(m.get(7), "D")  # end is excluded
        self.assertEqual(m.get(8), "D")
        self._check(m)

    # 17
    def test_default_value_not_stored(self):
        m = IntervalMap(default="D")
        m.assign(1, 10, "D")
        self.assertEqual(m.segments(), [])
        m.assign(1, 10, "A")
        m.assign(1, 10, "D")
        self.assertEqual(m.segments(), [])
        self._check(m)

    # 18
    def test_invariants_after_many_ops(self):
        m = IntervalMap(default="D")
        ops = [
            (1, 10, "A"),
            (3, 5, "B"),
            (7, 9, "C"),
            (2, 8, "A"),
            (5, 6, "D"),
            (4, 7, "B"),
            (0, 100, "Z"),
            (10, 20, "D"),
        ]
        for a, b, v in ops:
            m.assign(a, b, v)
            self._check(m)

    # 19  (extra) -- assign default in the middle splits a segment
    def test_split_with_default_in_middle(self):
        m = IntervalMap(default="D")
        m.assign(0, 10, "A")
        m.assign(4, 6, "D")
        self.assertEqual(m.segments(), [(0, 4, "A"), (6, 10, "A")])
        self._check(m)

    # 20  (extra) -- half-open boundary respected by delete
    def test_delete_does_not_touch_adjacent_due_to_half_open(self):
        m = IntervalMap(default="D")
        m.assign(1, 5, "A")
        m.assign(5, 10, "B")
        # delete(5, 7) starts exactly at the boundary; segment A ending
        # at 5 is *not* affected because intervals are half-open.
        m.delete(5, 7)
        self.assertEqual(m.segments(), [(1, 5, "A"), (7, 10, "B")])
        self._check(m)

    # 21  (extra) -- assign same value to a sub-range merges back
    def test_assign_same_value_to_part_of_segment(self):
        m = IntervalMap(default="D")
        m.assign(1, 10, "A")
        m.assign(3, 7, "A")
        self.assertEqual(m.segments(), [(1, 10, "A")])
        self._check(m)

    # 22  (extra) -- assigning default into empty map stays empty
    def test_assign_default_no_existing(self):
        m = IntervalMap(default="D")
        m.assign(1, 5, "D")
        self.assertEqual(m.segments(), [])
        self._check(m)


def _normalize_oracle(
    oracle: dict[int, Any], default: Any, point_lo: int, point_hi: int
) -> list[tuple]:
    """Convert a per-integer-point oracle into the expected segment list.

    Each integer ``p`` represents the unit interval ``[p, p + 1)``.  Adjacent
    points that share a non-default value are merged into a single segment.
    """
    segments: list[tuple] = []
    cur_start = None
    cur_end = None
    cur_val = None
    for p in range(point_lo, point_hi + 1):
        v = oracle.get(p, default)
        if v == default:
            if cur_val is not None:
                segments.append((cur_start, cur_end, cur_val))
                cur_val = None
        else:
            if cur_val is None:
                cur_start = p
                cur_end = p + 1
                cur_val = v
            elif cur_val == v and cur_end == p:
                cur_end = p + 1
            else:
                segments.append((cur_start, cur_end, cur_val))
                cur_start = p
                cur_end = p + 1
                cur_val = v
    if cur_val is not None:
        segments.append((cur_start, cur_end, cur_val))
    return segments


class FuzzTest(unittest.TestCase):
    """Deterministic fuzz test against a slow oracle."""

    def test_fuzz_against_oracle(self):
        rng = random.Random(12345)
        default = "D"
        m = IntervalMap(default=default)
        oracle: dict[int, Any] = {}
        LO, HI = -10, 10
        values = [default, "A", "B", "C"]
        n_ops = 300

        for op_idx in range(n_ops):
            mode = rng.randint(0, 9)
            if mode == 0:
                # start == end no-op
                a = rng.randint(LO, HI)
                b = a
            elif mode == 1:
                # start > end no-op
                a = rng.randint(LO, HI)
                b = rng.randint(LO, a) if a > LO else a
                if b == a:
                    b = a - 1  # ensure start > end
            else:
                a = rng.randint(LO, HI)
                b = rng.randint(LO, HI)
            v = rng.choice(values)

            m.assign(a, b, v)
            if a < b:
                for p in range(a, b):
                    oracle[p] = v

            m._check_invariants()

            for x in range(LO, HI + 1):
                expected = oracle.get(x, default)
                self.assertEqual(
                    m.get(x),
                    expected,
                    msg=(
                        f"op {op_idx}: get({x}) mismatch after "
                        f"assign({a}, {b}, {v!r})"
                    ),
                )

            expected_segs = _normalize_oracle(oracle, default, LO, HI - 1)
            self.assertEqual(
                m.segments(),
                expected_segs,
                msg=(
                    f"op {op_idx}: segments() mismatch after "
                    f"assign({a}, {b}, {v!r})"
                ),
            )


if __name__ == "__main__":
    unittest.main()
