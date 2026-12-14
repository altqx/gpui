#!/usr/bin/env python3
"""Generate GpuiTestVariable.ttf: one upright face with a `wght` axis (100-900, default 400).

The "m" glyph is a bar whose right edge moves with the weight, so a glyph
drawn at 600 has more ink than one drawn at 400. Tests use this to verify
that a requested weight reaches a variable face's `wght` axis.

Run from this directory: `python3 make_test_variable_font.py`.
"""

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib.tables.TupleVariation import TupleVariation

UPEM = 1000
OUT = "GpuiTestVariable.ttf"
ADVANCE = 900


def glyph(contours=()):
    pen = TTGlyphPen(None)
    for contour in contours:
        pen.moveTo(contour[0])
        for point in contour[1:]:
            pen.lineTo(point)
        pen.closePath()
    return pen.glyph()


def bar_deltas(dx):
    right_edge = [(0, 0), (dx, 0), (dx, 0), (0, 0)]
    phantom_points = [(0, 0)] * 4
    return right_edge + phantom_points


def main():
    builder = FontBuilder(UPEM, isTTF=True)
    builder.setupGlyphOrder([".notdef", "m", "space"])
    builder.setupCharacterMap({0x6D: "m", 0x20: "space"})
    builder.setupGlyf(
        {
            ".notdef": glyph(),
            "m": glyph([[(100, 0), (300, 0), (300, 700), (100, 700)]]),
            "space": glyph(),
        }
    )
    builder.setupHorizontalMetrics(
        {".notdef": (500, 0), "m": (ADVANCE, 100), "space": (ADVANCE, 0)}
    )
    builder.setupHorizontalHeader(ascent=800, descent=-200)
    builder.setupNameTable(
        {
            "familyName": "GpuiTestVariable",
            "styleName": "Regular",
            "uniqueFontIdentifier": "GpuiTestVariable-Regular",
            "fullName": "GpuiTestVariable",
            "psName": "GpuiTestVariable-Regular",
            "version": "Version 1.0",
        }
    )
    builder.setupOS2(
        usWeightClass=400,
        sTypoAscender=800,
        sTypoDescender=-200,
        usWinAscent=800,
        usWinDescent=200,
    )
    builder.setupPost()
    builder.setupFvar(axes=[("wght", 100, 400, 900, "Weight")], instances=[])
    builder.setupGvar(
        {
            "m": [
                TupleVariation({"wght": (-1.0, -1.0, 0.0)}, bar_deltas(-100)),
                TupleVariation({"wght": (0.0, 1.0, 1.0)}, bar_deltas(400)),
            ]
        }
    )
    builder.save(OUT)


if __name__ == "__main__":
    main()
