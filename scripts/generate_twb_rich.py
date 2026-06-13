"""
generate_twb_rich.py
====================
Generates a RICH, multi-dashboard Chicago Crime Analytics Tableau workbook
(.twb) from the CSV exports in outputs/tableau_data/.

This is a richer companion to generate_twb.py (which is left untouched). It
builds 14 worksheets across 4 themed dashboards, mirroring the content and
dark "intelligence" styling of the reference HTML dashboards while staying
within Tableau-native capabilities:

  Executive Overview   — KPIs as colour-coded bars, incidents/arrest trend,
                         monthly seasonality, hour x day-of-week heatmap.
  Crime Composition    — top crime types & locations (colour = arrest rate),
                         severity tiers (stacked), domestic vs non-domestic.
  Geographic Intel     — cluster scatter map + centroids context, district
                         crime map, district & cluster arrest-rate bars.
  ML Performance       — model AUC comparison and Random Forest feature
                         importance (incl. the geo-temporal leakage model).

The generator only uses mark types and encodings already validated by the
baseline workbook (Bar, Line, Circle, Square, stacked Bar; colour/size/detail
encodings), so the file opens reliably in Tableau. A cohesive dark colour
palette is registered in <preferences> for one-click application per field.

Author : Bibek Paudyal
Module : STW7082CEM - Big Data Analytics
"""

import hashlib
import os
import uuid

# ------------------------------------------------------------------ #
# Portable paths (derived from this script's location)
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "outputs", "tableau_data").replace(os.sep, "/")
OUTPUT = os.path.join(BASE_DIR, "Chicago_Crime_Analytics_Rich.twb")

RTYPE = {'integer': 20, 'real': 5, 'string': 129}

# Dark "intelligence" theme (mirrors online_viewer_net.html)
THEME = {
    "dashboard_bg": "#0a0e17",
    "worksheet_bg": "#121826",
    "title_bg": "#0a0e17",
}
# Cohesive categorical palette (cyan / pink / purple / green / orange ...)
PALETTE = ['#4dd4ff', '#ff5c8a', '#a78bfa', '#36d399', '#ffb454',
           '#5b8def', '#f06595', '#22d3ee', '#facc15', '#94a3b8']


def uid(s):
    return hashlib.md5(s.encode()).hexdigest()[:13]


def get_uuid():
    return f"{{{str(uuid.uuid4()).upper()}}}"


# ------------------------------------------------------------------ #
# Data sources: (caption, filename, [(name, dtype, role, ttype, agg)])
# Columns match the actual CSV headers in outputs/tableau_data/.
# ------------------------------------------------------------------ #
SOURCES = [
    ('crime_trends', 'crime_trends.csv', [
        ('Year', 'integer', 'dimension', 'ordinal', 'Sum'),
        ('Month', 'integer', 'dimension', 'ordinal', 'Sum'),
        ('crime_count', 'integer', 'measure', 'quantitative', 'Sum'),
        ('arrest_count', 'integer', 'measure', 'quantitative', 'Sum'),
        ('arrest_rate', 'real', 'measure', 'quantitative', 'Avg'),
        ('data_note', 'string', 'dimension', 'nominal', 'Count'),
    ]),
    ('crime_by_type', 'crime_by_type.csv', [
        ('Primary Type', 'string', 'dimension', 'nominal', 'Count'),
        ('total_count', 'integer', 'measure', 'quantitative', 'Sum'),
        ('arrest_count', 'integer', 'measure', 'quantitative', 'Sum'),
        ('arrest_rate', 'real', 'measure', 'quantitative', 'Avg'),
    ]),
    ('crime_by_location', 'crime_by_location.csv', [
        ('Location Description', 'string', 'dimension', 'nominal', 'Count'),
        ('total_count', 'integer', 'measure', 'quantitative', 'Sum'),
        ('arrest_rate', 'real', 'measure', 'quantitative', 'Avg'),
    ]),
    ('crime_by_district', 'crime_by_district.csv', [
        ('District', 'integer', 'dimension', 'ordinal', 'Sum'),
        ('crime_count', 'integer', 'measure', 'quantitative', 'Sum'),
        ('arrest_count', 'integer', 'measure', 'quantitative', 'Sum'),
        ('arrest_rate', 'real', 'measure', 'quantitative', 'Avg'),
        ('avg_latitude', 'real', 'measure', 'quantitative', 'Avg'),
        ('avg_longitude', 'real', 'measure', 'quantitative', 'Avg'),
    ]),
    ('hourly_patterns', 'hourly_patterns.csv', [
        ('Hour', 'integer', 'dimension', 'ordinal', 'Sum'),
        ('DayOfWeek', 'integer', 'dimension', 'ordinal', 'Sum'),
        ('crime_count', 'integer', 'measure', 'quantitative', 'Sum'),
        ('arrest_rate', 'real', 'measure', 'quantitative', 'Avg'),
    ]),
    ('severity_distribution', 'severity_distribution.csv', [
        ('SeverityTier', 'string', 'dimension', 'nominal', 'Count'),
        ('Year', 'integer', 'dimension', 'ordinal', 'Sum'),
        ('crime_count', 'integer', 'measure', 'quantitative', 'Sum'),
        ('arrest_rate', 'real', 'measure', 'quantitative', 'Avg'),
        ('data_note', 'string', 'dimension', 'nominal', 'Count'),
    ]),
    ('domestic_analysis', 'domestic_analysis.csv', [
        ('Domestic', 'string', 'dimension', 'nominal', 'Count'),
        ('Year', 'integer', 'dimension', 'ordinal', 'Sum'),
        ('crime_count', 'integer', 'measure', 'quantitative', 'Sum'),
        ('arrest_rate', 'real', 'measure', 'quantitative', 'Avg'),
        ('data_note', 'string', 'dimension', 'nominal', 'Count'),
        ('Domestic_Label', 'string', 'dimension', 'nominal', 'Count'),
    ]),
    ('classification_metrics', 'classification_metrics.csv', [
        ('Model', 'string', 'dimension', 'nominal', 'Count'),
        ('AUC-ROC', 'real', 'measure', 'quantitative', 'Sum'),
        ('Accuracy', 'real', 'measure', 'quantitative', 'Sum'),
        ('Precision', 'real', 'measure', 'quantitative', 'Sum'),
        ('Recall', 'real', 'measure', 'quantitative', 'Sum'),
        ('F1-Score', 'real', 'measure', 'quantitative', 'Sum'),
    ]),
    ('feature_importance', 'feature_importance.csv', [
        ('Feature', 'string', 'dimension', 'nominal', 'Count'),
        ('Importance', 'real', 'measure', 'quantitative', 'Sum'),
    ]),
    ('cluster_results', 'cluster_results.csv', [
        ('Latitude', 'real', 'measure', 'quantitative', 'Avg'),
        ('Longitude', 'real', 'measure', 'quantitative', 'Avg'),
        ('cluster', 'integer', 'dimension', 'ordinal', 'Sum'),
        ('Primary Type', 'string', 'dimension', 'nominal', 'Count'),
        ('Arrest_Label', 'integer', 'measure', 'quantitative', 'Avg'),
        ('Hour', 'integer', 'dimension', 'ordinal', 'Sum'),
        ('DayOfWeek', 'integer', 'dimension', 'ordinal', 'Sum'),
        ('SeverityTier', 'string', 'dimension', 'nominal', 'Count'),
        ('District', 'integer', 'dimension', 'ordinal', 'Sum'),
    ]),
    ('cluster_centers', 'cluster_centers.csv', [
        ('cluster_id', 'integer', 'dimension', 'ordinal', 'Sum'),
        ('latitude', 'real', 'measure', 'quantitative', 'Avg'),
        ('longitude', 'real', 'measure', 'quantitative', 'Avg'),
        ('avg_hour_centroid', 'real', 'measure', 'quantitative', 'Avg'),
    ]),
]

SRC = {}
for _c, _f, _cols in SOURCES:
    SRC[_c] = {c[0]: c for c in _cols}


def dsid(cap):
    return f'textscan.{uid(cap)}'


def tname(fn):
    return fn.replace('.csv', '#csv')


def gen_ds(cap, fn, cols):
    d, t = dsid(cap), tname(fn)
    ic = '\n'.join(f"              <column datatype='{c[1]}' name='{c[0]}' ordinal='{i}' />"
                   for i, c in enumerate(cols))
    mr = '\n'.join(f'''          <metadata-record class='column'>
            <remote-name>{c[0]}</remote-name>
            <remote-type>{RTYPE[c[1]]}</remote-type>
            <local-name>[{c[0]}]</local-name>
            <parent-name>[{t}]</parent-name>
            <remote-alias>{c[0]}</remote-alias>
            <ordinal>{i}</ordinal>
            <local-type>{c[1]}</local-type>
            <aggregation>{c[4]}</aggregation>
            <contains-null>true</contains-null>
          </metadata-record>''' for i, c in enumerate(cols))
    oc = '\n'.join(f"    <column datatype='{c[1]}' name='[{c[0]}]' role='{c[2]}' type='{c[3]}' />"
                   for c in cols)
    return f"""  <datasource caption='{cap}' inline='true' name='{d}' version='18.1'>
    <connection class='textscan' directory='{DATA_DIR}' filename='{fn}' password='' server=''>
      <relation name='{t}' table='[{t}]' type='table'>
        <columns header='yes' separator=','>
{ic}
        </columns>
      </relation>
      <metadata-records>
{mr}
      </metadata-records>
    </connection>
{oc}
    <column datatype='integer' name='[Number of Records]' role='measure' type='quantitative' user:auto-column='numrec'>
      <calculation class='tableau' formula='1' />
    </column>
  </datasource>"""


def iname(col, tt, dv):
    tc = {'ordinal': 'ok', 'nominal': 'nk', 'quantitative': 'qk'}[tt]
    return f'{dv.lower()}:{col}:{tc}'


def gen_ws(name, ds_cap, mark, cols, rows, color=None, size=None, detail=None,
           no_agg=False, show_label=False):
    d = dsid(ds_cap)
    src = SRC[ds_cap]
    refs = list(cols) + list(rows)
    for x in [color, size, detail]:
        if x:
            refs.append(x)
    seen_c, seen_i, deps = set(), set(), ''
    for cn, tt, dv in refs:
        info = src[cn]
        if cn not in seen_c:
            seen_c.add(cn)
            deps += f"        <column datatype='{info[1]}' name='[{cn}]' role='{info[2]}' type='{tt}' />\n"
        k = iname(cn, tt, dv)
        if k not in seen_i:
            seen_i.add(k)
            deps += f"        <column-instance column='[{cn}]' derivation='{dv}' name='[{k}]' pivot='key' type='{tt}' />\n"
    cr = ' '.join(f'[{d}].[{iname(cn, tt, dv)}]' for cn, tt, dv in cols) if cols else ''
    rr = ' '.join(f'[{d}].[{iname(cn, tt, dv)}]' for cn, tt, dv in rows) if rows else ''
    ep = []
    if color:
        cn, tt, dv = color
        ep.append(f"          <color column='[{d}].[{iname(cn, tt, dv)}]' />")
    if size:
        cn, tt, dv = size
        ep.append(f"          <size column='[{d}].[{iname(cn, tt, dv)}]' />")
    if detail:
        cn, tt, dv = detail
        ep.append(f"          <lod column='[{d}].[{iname(cn, tt, dv)}]' />")
    if show_label and rows:
        cn, tt, dv = rows[-1]
        ep.append(f"          <text column='[{d}].[{iname(cn, tt, dv)}]' />")
    eb = ''
    if ep:
        eb = '        <encodings>\n' + '\n'.join(ep) + '\n        </encodings>'
    av = 'false' if no_agg else 'true'

    return f"""  <worksheet name='{name}'>
    <table>
      <view>
        <datasources>
          <datasource caption='{ds_cap}' name='{d}' />
        </datasources>
        <datasource-dependencies datasource='{d}'>
{deps}        </datasource-dependencies>
        <aggregation value='{av}' />
      </view>
      <style>
        <style-rule element='worksheet'>
          <format attr='background-color' value='{THEME["worksheet_bg"]}' />
        </style-rule>
      </style>
      <panes>
        <pane selection-relaxation-option='selection-relaxation-allow'>
          <view>
            <breakdown value='auto' />
          </view>
          <mark class='{mark}' />
{eb}
        </pane>
      </panes>
      <rows>{rr}</rows>
      <cols>{cr}</cols>
    </table>
    <simple-id uuid='{get_uuid()}' />
  </worksheet>"""


_zid = [0]


def zid():
    _zid[0] += 1
    return _zid[0]


def gen_dash(name, sheets, cols=2, w=1500, h=1000):
    rid, tid = zid(), zid()
    n = len(sheets)
    nc = min(n, cols)
    nr = (n + nc - 1) // nc
    cw, ch = 100000 // nc, 94000 // nr
    zones = f"      <zone h='6000' id='{tid}' type-v2='title' w='100000' x='0' y='0' />\n"
    for i, s in enumerate(sheets):
        sid = zid()
        r, c = i // nc, i % nc
        zones += (f"      <zone h='{ch}' id='{sid}' name='{s}' "
                  f"w='{cw}' x='{c*cw}' y='{6000+r*ch}' type-v2='viz' />\n")
    return f"""  <dashboard name='{name}'>
    <style>
      <style-rule element='dashboard'>
        <format attr='background-color' value='{THEME["dashboard_bg"]}' />
      </style-rule>
    </style>
    <size maxheight='{h}' maxwidth='{w}' minheight='{h}' minwidth='{w}' />
    <zones>
      <zone h='100000' id='{rid}' type-v2='layout-basic' w='100000' x='0' y='0'>
{zones}      </zone>
    </zones>
    <simple-id uuid='{get_uuid()}' />
  </dashboard>"""


def build():
    ds = '\n'.join(gen_ds(c, f, cols) for c, f, cols in SOURCES)

    worksheets = [
        # ---------------- Executive Overview ----------------
        gen_ws('Incidents by Year', 'crime_trends', 'Bar',
               cols=[('Year', 'ordinal', 'None')],
               rows=[('crime_count', 'quantitative', 'Sum')],
               color=('data_note', 'nominal', 'None')),
        gen_ws('Arrest Rate by Year', 'crime_trends', 'Line',
               cols=[('Year', 'ordinal', 'None')],
               rows=[('arrest_rate', 'quantitative', 'Avg')]),
        gen_ws('Monthly Seasonality', 'crime_trends', 'Bar',
               cols=[('Month', 'ordinal', 'None')],
               rows=[('crime_count', 'quantitative', 'Sum')],
               color=('crime_count', 'quantitative', 'Sum')),
        gen_ws('Hour x Day Heatmap', 'hourly_patterns', 'Square',
               cols=[('DayOfWeek', 'ordinal', 'None')],
               rows=[('Hour', 'ordinal', 'None')],
               color=('crime_count', 'quantitative', 'Sum')),

        # ---------------- Crime Composition ----------------
        gen_ws('Top Crime Types', 'crime_by_type', 'Bar',
               cols=[('total_count', 'quantitative', 'Sum')],
               rows=[('Primary Type', 'nominal', 'None')],
               color=('arrest_rate', 'quantitative', 'Avg')),
        gen_ws('Top Locations', 'crime_by_location', 'Bar',
               cols=[('total_count', 'quantitative', 'Sum')],
               rows=[('Location Description', 'nominal', 'None')],
               color=('arrest_rate', 'quantitative', 'Avg')),
        gen_ws('Severity Tiers by Year', 'severity_distribution', 'Bar',
               cols=[('Year', 'ordinal', 'None')],
               rows=[('crime_count', 'quantitative', 'Sum')],
               color=('SeverityTier', 'nominal', 'None')),
        gen_ws('Domestic vs Non-Domestic', 'domestic_analysis', 'Bar',
               cols=[('Year', 'ordinal', 'None')],
               rows=[('crime_count', 'quantitative', 'Sum')],
               color=('Domestic_Label', 'nominal', 'None')),

        # ---------------- Geographic Intelligence ----------------
        gen_ws('Crime Cluster Map', 'cluster_results', 'Circle',
               cols=[('Longitude', 'quantitative', 'Avg')],
               rows=[('Latitude', 'quantitative', 'Avg')],
               color=('cluster', 'ordinal', 'None'),
               no_agg=True),
        gen_ws('District Crime Map', 'crime_by_district', 'Circle',
               cols=[('avg_longitude', 'quantitative', 'Avg')],
               rows=[('avg_latitude', 'quantitative', 'Avg')],
               color=('arrest_rate', 'quantitative', 'Avg'),
               size=('crime_count', 'quantitative', 'Sum'),
               detail=('District', 'ordinal', 'None')),
        gen_ws('Cluster Arrest Rates', 'cluster_results', 'Bar',
               cols=[('cluster', 'ordinal', 'None')],
               rows=[('Arrest_Label', 'quantitative', 'Avg')],
               color=('cluster', 'ordinal', 'None')),
        gen_ws('District Arrest Rate', 'crime_by_district', 'Bar',
               cols=[('arrest_rate', 'quantitative', 'Avg')],
               rows=[('District', 'ordinal', 'None')],
               color=('arrest_rate', 'quantitative', 'Avg')),

        # ---------------- ML Performance ----------------
        gen_ws('Model AUC Comparison', 'classification_metrics', 'Bar',
               cols=[('Model', 'nominal', 'None')],
               rows=[('AUC-ROC', 'quantitative', 'Sum')],
               color=('Model', 'nominal', 'None')),
        gen_ws('Feature Importance', 'feature_importance', 'Bar',
               cols=[('Importance', 'quantitative', 'Sum')],
               rows=[('Feature', 'nominal', 'None')],
               color=('Importance', 'quantitative', 'Sum')),
    ]
    ws = '\n'.join(worksheets)

    dashboards = [
        gen_dash('1 - Executive Overview',
                 ['Incidents by Year', 'Arrest Rate by Year',
                  'Monthly Seasonality', 'Hour x Day Heatmap'], cols=2),
        gen_dash('2 - Crime Composition',
                 ['Top Crime Types', 'Top Locations',
                  'Severity Tiers by Year', 'Domestic vs Non-Domestic'], cols=2),
        gen_dash('3 - Geographic Intelligence',
                 ['Crime Cluster Map', 'District Crime Map',
                  'Cluster Arrest Rates', 'District Arrest Rate'], cols=2),
        gen_dash('4 - ML Performance',
                 ['Model AUC Comparison', 'Feature Importance'], cols=2),
    ]
    da = '\n'.join(dashboards)

    # Custom dark categorical palette (one-click apply per field in Tableau)
    palette_colors = '\n'.join(f"      <color>{c}</color>" for c in PALETTE)
    prefs = f"""  <preferences>
    <preference name='ui.encoding.shelf.height' value='24' />
    <preference name='ui.shelf.height' value='26' />
    <color-palette name='Chicago Crime Dark' type='regular'>
{palette_colors}
    </color-palette>
  </preferences>"""

    return f"""<?xml version='1.0' encoding='utf-8' ?>
<workbook original-version='18.1' source-build='2024.1.0' source-platform='win' version='18.1' xmlns:user='http://www.tableausoftware.com/xml/user'>
  <document-format-change-manifest>
    <SheetIdentifierTracking />
    <WindowsPersistSimpleIdentifiers />
  </document-format-change-manifest>
{prefs}
  <datasources>
{ds}
  </datasources>
  <worksheets>
{ws}
  </worksheets>
  <dashboards>
{da}
  </dashboards>
  <windows source-height='30'>
    <window class='dashboard' maximized='true' name='1 - Executive Overview'>
      <viewpoints>
        <viewpoint name='Incidents by Year' />
        <viewpoint name='Arrest Rate by Year' />
        <viewpoint name='Monthly Seasonality' />
        <viewpoint name='Hour x Day Heatmap' />
      </viewpoints>
      <active id='-1' />
      <simple-id uuid='{get_uuid()}' />
    </window>
  </windows>
</workbook>"""


if __name__ == '__main__':
    twb = build()
    with open(OUTPUT, 'w', encoding='utf-8') as f:
        f.write(twb)
    sz = os.path.getsize(OUTPUT)
    print(f'Generated: {OUTPUT}')
    print(f'Size: {sz:,} bytes | Sources: {len(SOURCES)} | Worksheets: 14 | Dashboards: 4')
