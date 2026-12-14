#include <QFile>
#include <QFont>
#include <QFontDatabase>
#include <QGlyphRun>
#include <QGuiApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTextLayout>
#include <algorithm>
#include <cstdio>

static int utf8Offset(const QString &text, int utf16Index) {
    return text.left(utf16Index).toUtf8().size();
}

int main(int argc, char **argv) {
    QGuiApplication app(argc, argv);
    if (argc < 3) {
        std::fprintf(stderr, "usage: qtref cases.json out.json font...\n");
        return 2;
    }
    for (int i = 3; i < argc; ++i) {
        if (QFontDatabase::addApplicationFont(QString::fromLocal8Bit(argv[i])) < 0) {
            std::fprintf(stderr, "cannot load font %s\n", argv[i]);
            return 1;
        }
    }

    QFile casesFile(QString::fromLocal8Bit(argv[1]));
    casesFile.open(QIODevice::ReadOnly);
    const QJsonArray cases = QJsonDocument::fromJson(casesFile.readAll()).array();

    QJsonArray out;
    for (const auto &caseValue : cases) {
        const QJsonObject testCase = caseValue.toObject();
        const QString text = testCase["text"].toString();
        QStringList families;
        for (const auto &family : testCase["families"].toArray())
            families << family.toString();

        QFont font;
        font.setFamilies(families);
        font.setPixelSize(testCase["font_size"].toInt());
        font.setHintingPreference(QFont::PreferNoHinting);
        font.setKerning(true);

        QTextLayout layout(text, font);
        QTextOption option;
        option.setWrapMode(QTextOption::WrapAtWordBoundaryOrAnywhere);
        layout.setTextOption(option);
        layout.beginLayout();
        QJsonArray lines;
        for (;;) {
            QTextLine line = layout.createLine();
            if (!line.isValid())
                break;
            line.setLineWidth(testCase["width"].toDouble());
        }
        layout.endLayout();

        for (int ix = 0; ix < layout.lineCount(); ++ix) {
            const QTextLine line = layout.lineAt(ix);
            QList<std::pair<double, int>> words;
            const int lineEnd = line.textStart() + line.textLength();
            int wordStart = -1;
            for (int i = line.textStart(); i <= lineEnd; ++i) {
                const bool space = i == lineEnd || text.at(i) == QLatin1Char(' ');
                if (!space && wordStart < 0)
                    wordStart = i;
                if (space && wordStart >= 0) {
                    double left = 1e9, right = -1e9;
                    for (int c = wordStart; c < i; ++c) {
                        int cursor = c;
                        const double leading = line.cursorToX(&cursor, QTextLine::Leading);
                        cursor = c;
                        const double trailing = line.cursorToX(&cursor, QTextLine::Trailing);
                        if (leading == trailing)
                            continue;
                        left = std::min({left, leading, trailing});
                        right = std::max({right, leading, trailing});
                    }
                    if (left <= right)
                        words.append({(left + right) / 2, utf8Offset(text, wordStart)});
                    wordStart = -1;
                }
            }
            std::stable_sort(words.begin(), words.end(),
                             [](const auto &a, const auto &b) { return a.first < b.first; });
            QJsonArray visual;
            for (const auto &[x, start] : words)
                visual.append(start);
            QJsonObject lineObject;
            lineObject["start"] = utf8Offset(text, line.textStart());
            lineObject["end"] = utf8Offset(text, line.textStart() + line.textLength());
            lineObject["visual"] = visual;
            lineObject["natural_width"] = line.naturalTextWidth();
            lines.append(lineObject);
        }

        QJsonObject result = testCase;
        result["lines"] = lines;
        out.append(result);
    }

    QFile outFile(QString::fromLocal8Bit(argv[2]));
    outFile.open(QIODevice::WriteOnly);
    outFile.write(QJsonDocument(out).toJson(QJsonDocument::Indented));
    return 0;
}
