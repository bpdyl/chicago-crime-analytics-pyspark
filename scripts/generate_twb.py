"""Generate Chicago Crime Analytics Tableau Workbook (.twb)"""
import hashlib
import os
import uuid

# Derive paths from this script's location so the generator is portable
# across machines (no hardcoded absolute paths).
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Tableau's textscan 'directory' attribute uses forward slashes.
DATA_DIR = os.path.join(BASE_DIR, "outputs", "tableau_data").replace(os.sep, "/")
OUTPUT = os.path.join(BASE_DIR, "Chicago_Crime_Analytics.twb")
RTYPE = {'integer': 20, 'real': 5, 'string': 129}

def uid(s):
    return hashlib.md5(s.encode()).hexdigest()[:13]

def get_uuid():
    # Tableau relies heavily on formatting unique UUIDs wrapped in curly braces
    return f"{{{str(uuid.uuid4()).upper()}}}"

# (caption, filename, [(name, dtype, role, ttype, agg)])
SOURCES = [
    ('crime_trends', 'crime_trends.csv', [
        ('Year','integer','dimension','ordinal','Sum'),
        ('Month','integer','dimension','ordinal','Sum'),
        ('crime_count','integer','measure','quantitative','Sum'),
        ('arrest_count','integer','measure','quantitative','Sum'),
        ('arrest_rate','real','measure','quantitative','Avg'),
        ('data_note','string','dimension','nominal','Count'),
    ]),
    ('crime_by_district', 'crime_by_district.csv', [
        ('District','integer','dimension','ordinal','Sum'),
        ('crime_count','integer','measure','quantitative','Sum'),
        ('arrest_count','integer','measure','quantitative','Sum'),
        ('arrest_rate','real','measure','quantitative','Avg'),
        ('avg_latitude','real','measure','quantitative','Avg'),
        ('avg_longitude','real','measure','quantitative','Avg'),
    ]),
    ('hourly_patterns', 'hourly_patterns.csv', [
        ('Hour','integer','dimension','ordinal','Sum'),
        ('DayOfWeek','integer','dimension','ordinal','Sum'),
        ('crime_count','integer','measure','quantitative','Sum'),
        ('arrest_rate','real','measure','quantitative','Avg'),
    ]),
    ('crime_by_type', 'crime_by_type.csv', [
        ('Primary Type','string','dimension','nominal','Count'),
        ('total_count','integer','measure','quantitative','Sum'),
        ('arrest_count','integer','measure','quantitative','Sum'),
        ('arrest_rate','real','measure','quantitative','Avg'),
    ]),
    ('classification_metrics', 'classification_metrics.csv', [
        ('Model','string','dimension','nominal','Count'),
        ('AUC-ROC','real','measure','quantitative','Sum'),
        ('Accuracy','real','measure','quantitative','Sum'),
        ('Precision','real','measure','quantitative','Sum'),
        ('Recall','real','measure','quantitative','Sum'),
        ('F1-Score','real','measure','quantitative','Sum'),
    ]),
    ('feature_importance', 'feature_importance.csv', [
        ('Feature','string','dimension','nominal','Count'),
        ('Importance','real','measure','quantitative','Sum'),
    ]),
    ('cluster_results', 'cluster_results.csv', [
        ('Latitude','real','measure','quantitative','Avg'),
        ('Longitude','real','measure','quantitative','Avg'),
        ('cluster','integer','dimension','ordinal','Sum'),
        ('Primary Type','string','dimension','nominal','Count'),
        ('Arrest_Label','integer','measure','quantitative','Avg'),
        ('Hour','integer','dimension','ordinal','Sum'),
        ('DayOfWeek','integer','dimension','ordinal','Sum'),
        ('SeverityTier','string','dimension','nominal','Count'),
        ('District','integer','dimension','ordinal','Sum'),
    ]),
    ('cluster_centers', 'cluster_centers.csv', [
        ('cluster_id','integer','dimension','ordinal','Sum'),
        ('latitude','real','measure','quantitative','Avg'),
        ('longitude','real','measure','quantitative','Avg'),
        ('avg_hour_centroid','real','measure','quantitative','Avg'),
    ]),
    ('domestic_analysis', 'domestic_analysis.csv', [
        ('Domestic','string','dimension','nominal','Count'),
        ('Year','integer','dimension','ordinal','Sum'),
        ('crime_count','integer','measure','quantitative','Sum'),
        ('arrest_rate','real','measure','quantitative','Avg'),
        ('data_note','string','dimension','nominal','Count'),
        ('Domestic_Label','string','dimension','nominal','Count'),
    ]),
]

SRC = {}
for _c, _f, _cols in SOURCES:
    SRC[_c] = {c[0]: c for c in _cols}

def dsid(cap): return f'textscan.{uid(cap)}'
def tname(fn): return fn.replace('.csv', '#csv')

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
    tc = {'ordinal':'ok','nominal':'nk','quantitative':'qk'}[tt]
    return f'{dv.lower()}:{col}:{tc}'

def gen_ws(name, ds_cap, mark, cols, rows, color=None, size=None, detail=None, no_agg=False):
    d = dsid(ds_cap)
    src = SRC[ds_cap]
    refs = list(cols) + list(rows)
    for x in [color, size, detail]:
        if x: refs.append(x)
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
    cr = ' '.join(f'[{d}].[{iname(cn,tt,dv)}]' for cn,tt,dv in cols) if cols else ''
    rr = ' '.join(f'[{d}].[{iname(cn,tt,dv)}]' for cn,tt,dv in rows) if rows else ''
    ep = []
    if color:
        cn,tt,dv = color
        ep.append(f"          <color column='[{d}].[{iname(cn,tt,dv)}]' />")
    if size:
        cn,tt,dv = size
        ep.append(f"          <size column='[{d}].[{iname(cn,tt,dv)}]' />")
    if detail:
        cn,tt,dv = detail
        ep.append(f"          <lod column='[{d}].[{iname(cn,tt,dv)}]' />")
    eb = ''
    if ep:
        eb = '        <encodings>\n' + '\n'.join(ep) + '\n        </encodings>'
    av = 'false' if no_agg else 'true'
    
    # FIX: Added required <simple-id> elements inside worksheet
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
          <format attr='background-color' value='#282C34' />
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

def gen_dash(name, sheets, w=1400, h=900):
    rid, tid = zid(), zid()
    n = len(sheets)
    nc = min(n, 2)
    nr = (n + nc - 1) // nc
    cw, ch = 100000 // nc, 95000 // nr
    zones = f"      <zone h='5000' id='{tid}' type-v2='title' w='100000' x='0' y='0' />\n"
    for i, s in enumerate(sheets):
        sid = zid()
        r, c = i // nc, i % nc
        zones += f"      <zone h='{ch}' id='{sid}' name='{s}' type-v2='viz' w='{cw}' x='{c*cw}' y='{5000+r*ch}' />\n"
        
    # FIX: Dashboards need an explicit style layout, size, then zones, followed by simple-id
    return f"""  <dashboard name='{name}'>
    <style>
      <style-rule element='dashboard'>
        <format attr='background-color' value='#1E2229' />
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
    ds = '\n'.join(gen_ds(c,f,cols) for c,f,cols in SOURCES)
    ws = '\n'.join([
        gen_ws('Crime Trends','crime_trends','Line',
               cols=[('Year','ordinal','None')],
               rows=[('crime_count','quantitative','Sum')]),
        gen_ws('District Map','crime_by_district','Circle',
               cols=[('avg_longitude','quantitative','Avg')],
               rows=[('avg_latitude','quantitative','Avg')],
               color=('arrest_rate','quantitative','Avg'),
               size=('crime_count','quantitative','Sum'),
               detail=('District','ordinal','None')),
        gen_ws('Hourly Heatmap','hourly_patterns','Square',
               cols=[('DayOfWeek','ordinal','None')],
               rows=[('Hour','ordinal','None')],
               color=('crime_count','quantitative','Sum')),
        gen_ws('Top Crime Types','crime_by_type','Bar',
               cols=[('total_count','quantitative','Sum')],
               rows=[('Primary Type','nominal','None')],
               color=('arrest_rate','quantitative','Avg')),
        gen_ws('Model Comparison','classification_metrics','Bar',
               cols=[('Model','nominal','None')],
               rows=[('Accuracy','quantitative','Sum')],
               color=('Model','nominal','None')),
        gen_ws('Feature Importance','feature_importance','Bar',
               cols=[('Importance','quantitative','Sum')],
               rows=[('Feature','nominal','None')],
               color=('Importance','quantitative','Sum')),
        gen_ws('Cluster Map','cluster_results','Circle',
               cols=[('Longitude','quantitative','Avg')],
               rows=[('Latitude','quantitative','Avg')],
               color=('cluster','ordinal','None'),
               no_agg=True),
        gen_ws('Cluster Arrest Rates','cluster_results','Bar',
               cols=[('cluster','ordinal','None')],
               rows=[('Arrest_Label','quantitative','Avg')],
               color=('cluster','ordinal','None')),
    ])
    da = '\n'.join([
        gen_dash('1 - Executive Overview',
                 ['Crime Trends','District Map','Hourly Heatmap','Top Crime Types']),
        gen_dash('2 - ML Model Performance',
                 ['Model Comparison','Feature Importance']),
        gen_dash('3 - Geographic Clustering',
                 ['Cluster Map','Cluster Arrest Rates']),
    ])
    
    # FIX: Added <simple-id> inside the dashboard <window> tracking element to pass the final schema check
    return f"""<?xml version='1.0' encoding='utf-8' ?>
<workbook original-version='18.1' source-build='2024.1.0' source-platform='win' version='18.1' xmlns:user='http://www.tableausoftware.com/xml/user'>
  <document-format-change-manifest>
    <SheetIdentifierTracking />
    <WindowsPersistSimpleIdentifiers />
  </document-format-change-manifest>
  <preferences>
    <preference name='ui.encoding.shelf.height' value='24' />
    <preference name='ui.shelf.height' value='26' />
  </preferences>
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
        <viewpoint name='Crime Trends' />
        <viewpoint name='District Map' />
        <viewpoint name='Hourly Heatmap' />
        <viewpoint name='Top Crime Types' />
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
    print(f'Size: {sz:,} bytes | Sources: {len(SOURCES)} | Worksheets: 8 | Dashboards: 3')