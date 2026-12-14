#!/usr/bin/env python3
"""Generate GpuiTestHebrew.ttf: one face that maps only U+05D0 HEBREW LETTER ALEF.

It has no Latin glyphs, like the script-only Noto, Arabic and Indic families
installed on most Linux systems. Tests use it to verify that such a family can
be requested by name.

Run from this directory: `python3 make_test_hebrew_font.py`.
"""

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

UPEM = 1000
OUT = "GpuiTestHebrew.ttf"


def glyph(contours=()):
    pen = TTGlyphPen(None)
    for contour in contours:
        pen.moveTo(contour[0])
        for point in contour[1:]:
            pen.lineTo(point)
        pen.closePath()
    return pen.glyph()


def main():
    builder = FontBuilder(UPEM, isTTF=True)
    builder.setupGlyphOrder([".notdef", "alef"])
    builder.setupCharacterMap({0x05D0: "alef"})
    builder.setupGlyf(
        {
            ".notdef": glyph(),
            "alef": glyph([[(100, 0), (500, 0), (500, 700), (100, 700)]]),
        }
    )
    builder.setupHorizontalMetrics({".notdef": (500, 0), "alef": (600, 100)})
    builder.setupHorizontalHeader(ascent=800, descent=-200)
    builder.setupNameTable(
        {
            "familyName": "GpuiTestHebrew",
            "styleName": "Regular",
            "uniqueFontIdentifier": "GpuiTestHebrew-Regular",
            "fullName": "GpuiTestHebrew",
            "psName": "GpuiTestHebrew-Regular",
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
    builder.save(OUT)


if __name__ == "__main__":
    main()
