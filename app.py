import math
import html
import io
import zipfile
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title='API 2000 Tank Venting Workbench', page_icon='🏭', layout='wide')
st.title('Tank Venting, Fire Load & PVRV Sizing')
st.caption('Stepwise API 2000 engineering worksheet | Vertical, horizontal and rectangular tanks')
st.warning('PRELIMINARY ONLY. API 2000 tables are not reproduced. Enter verified values from the licensed edition and approved project basis. Vendor-certified capacities and independent checking are required for final sizing.')

with st.sidebar:
    st.header('Design record')
    project=st.text_input('Project', 'Tank venting study')
    tag=st.text_input('Tank tag', 'TK-001')
    edition=st.selectbox('Standard basis', ['API 2000, 7th edition (verify amendments)', 'Other project-approved API 2000 edition'])
    st.info('Workflow: 1 Geometry → 2 Chemical → 3 API tables → 4 Loads → 5 Valve checks')

step1,step2,step3,step4,step5=st.tabs(['1 · Tank & diagram','2 · Chemical properties','3 · API 2000 tables','4 · Venting & fire loads','5 · PVRV checks & export'])
with step1:
    st.subheader('Tank configuration and dimensions')
    kind=st.selectbox('Tank geometry', ['Vertical cylindrical','Horizontal cylindrical','Rectangular'])
    a,b,c=st.columns(3)
    with a:
        if kind=='Rectangular':
            length=st.number_input('Length L (m)',0.01,10000.0,8.0)
        else:
            diameter=st.number_input('Diameter D (m)',0.01,10000.0,8.0)
    with b:
        if kind=='Rectangular': width=st.number_input('Width W (m)',0.01,10000.0,5.0)
        else: length=st.number_input('Shell length / height H (m)',0.01,10000.0,6.0)
    with c:
        if kind=='Rectangular': height=st.number_input('Tank height H (m)',0.01,10000.0,4.0)
        elif kind=='Vertical cylindrical': height=length
        else: height=diameter
        level=st.number_input('Liquid level h (m)',0.0,float(height),min(3.0,float(height)))
    if kind=='Rectangular':
        volume=length*width*height
        # fire exposure: all four vertical walls wetted to the fire-height limit, not bottom or roof
        area=2*(length+width)*min(level,9.14)
        dims=f'L = {length:g} m | W = {width:g} m | H = {height:g} m'
    elif kind=='Vertical cylindrical':
        volume=math.pi*diameter**2*height/4
        area=math.pi*diameter*min(level,9.14)
        dims=f'D = {diameter:g} m | H = {height:g} m'
    else:
        volume=math.pi*diameter**2*length/4
        area=None
        dims=f'D = {diameter:g} m | L = {length:g} m'
    override=st.checkbox('Use independently verified fire wetted area',value=kind=='Horizontal cylindrical')
    if override:
        area=st.number_input('Verified fire wetted area (m²)',0.0,1e9,100.0,help='For horizontal tanks include applicable head geometry and fire exposure limitations. For rectangular tanks verify all exposed wetted walls and project fire criteria.')
    st.metric('Gross tank volume',f'{volume:,.2f} m³')
    if area is not None: st.metric('Fire wetted area (screening)',f'{area:,.2f} m²')
    st.caption('Rectangular tank fire area assumes all four sidewalls are fire-exposed, no bottom/roof, and 9.14 m maximum wetted height. Confirm applicability of API 2000 to this tank construction and design pressure.')
    # Parameterized engineering schematic. SVG is live UI, not a raster background asset.
    if kind=='Rectangular':
        tank='<polygon points="140,125 345,125 390,96 185,96" fill="#dbeafe" stroke="#2563eb" stroke-width="3"/><polygon points="345,125 390,96 390,315 345,344" fill="#bfdbfe" stroke="#2563eb" stroke-width="3"/><rect x="140" y="125" width="205" height="219" rx="3" fill="#eff6ff" stroke="#2563eb" stroke-width="3"/><rect x="143" y="245" width="199" height="96" fill="#67e8f9" opacity=".65"/><line x1="140" y1="245" x2="345" y2="245" stroke="#0891b2" stroke-width="3"/>'
        dlabel=f'L {length:g} m  |  W {width:g} m'
    elif kind=='Vertical cylindrical':
        tank='<ellipse cx="243" cy="126" rx="103" ry="25" fill="#dbeafe" stroke="#2563eb" stroke-width="3"/><rect x="140" y="126" width="206" height="217" fill="#eff6ff" stroke="#2563eb" stroke-width="3"/><rect x="143" y="245" width="200" height="95" fill="#67e8f9" opacity=".65"/><line x1="140" y1="245" x2="346" y2="245" stroke="#0891b2" stroke-width="3"/><ellipse cx="243" cy="343" rx="103" ry="25" fill="#dbeafe" stroke="#2563eb" stroke-width="3"/>'
        dlabel=f'D {diameter:g} m'
    else:
        tank='<rect x="140" y="152" width="240" height="165" rx="79" fill="#eff6ff" stroke="#2563eb" stroke-width="3"/><path d="M 142 251 H 378 V 269 Q 355 316 260 317 Q 165 316 142 269 Z" fill="#67e8f9" opacity=".65"/><line x1="145" y1="251" x2="375" y2="251" stroke="#0891b2" stroke-width="3"/>'
        dlabel=f'D {diameter:g} m  |  L {length:g} m'
    schematic=f'''<div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:12px;padding:8px;color:#0f172a;font-family:Arial"><svg viewBox="0 0 700 430" width="100%" role="img" aria-label="Tank with dimensional annotations, pressure outbreathing valve and vacuum inbreathing valve"><defs><marker id="arr" markerWidth="7" markerHeight="7" refX="3" refY="3" orient="auto-start-reverse"><path d="M0,0 L6,3 L0,6Z" fill="#475569"/></marker></defs>{tank}<path d="M205 108 V68 H120" fill="none" stroke="#e76f00" stroke-width="6"/><polygon points="120,57 100,68 120,79" fill="#e76f00"/><path d="M282 108 V68 H400" fill="none" stroke="#16a34a" stroke-width="6"/><polygon points="400,57 420,68 400,79" fill="#16a34a"/><rect x="194" y="95" width="23" height="18" fill="#fb923c" stroke="#9a3412"/><rect x="271" y="95" width="23" height="18" fill="#86efac" stroke="#166534"/><text x="12" y="38" font-size="16" font-weight="bold" fill="#9a3412">OUTBREATHING (P)</text><text x="425" y="38" font-size="16" font-weight="bold" fill="#166534">INBREATHING (V)</text><text x="12" y="89" font-size="13" fill="#9a3412">Vapor out →</text><text x="432" y="89" font-size="13" fill="#166534">← Air / gas in</text><line x1="116" y1="126" x2="116" y2="344" stroke="#475569" stroke-width="2" marker-start="url(#arr)" marker-end="url(#arr)"/><text x="15" y="221" font-size="15" fill="#334155">H {height:g} m</text><line x1="140" y1="383" x2="346" y2="383" stroke="#475569" stroke-width="2" marker-start="url(#arr)" marker-end="url(#arr)"/><text x="158" y="407" font-size="15" fill="#334155">{html.escape(dlabel)}</text><text x="400" y="253" font-size="14" fill="#0369a1">Liquid level h = {level:g} m</text><line x1="343" y1="245" x2="394" y2="245" stroke="#0369a1" stroke-width="2"/></svg></div>'''
    components.html(schematic,height=455)
    st.caption('Conceptual schematic, not to scale. P and V represent pressure and vacuum sides of a PVRV; separate emergency venting may be required.')
with step2:
    st.subheader('Chemical selection and fluid design properties')
    chemical=st.selectbox('Chemical / tank service', ['Water','Methanol','Isopropyl alcohol (IPA)','Hexane','Diesel / gas oil','Custom chemical'])
    st.info('Chemical names are selectors only. No unverified physical-property values are auto-populated. Use properties at the relevant relieving conditions from an approved datasheet or simulator.')
    p1,p2,p3=st.columns(3)
    with p1:
        density=st.number_input('Liquid density (kg/m³)',0.01,5000.0,800.0)
        latent=st.number_input('Latent heat at relief (kJ/kg)',0.01,10000.0,350.0)
    with p2:
        mw=st.number_input('Vapor molecular weight (kg/kmol)',0.01,1000.0,72.0)
        vp=st.number_input('Vapor pressure at storage T (kPa abs)',0.0,1e5,20.0)
    with p3:
        t=st.number_input('Vapor temperature for volume (°C)',-273.0,1000.0,25.0)
        p=st.number_input('Reference absolute pressure (kPa)',0.01,1e5,101.325)
    st.caption('Displayed example numbers are placeholders, not properties for the selected chemical. Check vapor pressure effects on displacement factors and the vapor state used for conversion.')
with step3:
    st.subheader('Select controlled API 2000 table basis')
    st.markdown('**Step A:** Confirm the edition and normal venting method. **Step B:** Look up thermal breathing from Annex A. **Step C:** Enter fire heat input / environmental factor using the applicable tables.')
    table=pd.DataFrame([
        ['Annex A (normal venting)', 'Tank capacity and applicability', 'Thermal inbreathing and outbreathing lookup', 'Manual values below'],
        ['Table 3 / 4', 'Fire-exposure wetted area', 'Heat input in SI / USC units', 'Manual Q below'],
        ['Table 7 / 8', 'Wetted area and design-pressure basis', 'Emergency venting capacity in SI / USC units', 'Optional independent cross-check'],
        ['Table 9', 'Insulation, drainage and exposure basis', 'Environmental reduction factor F', 'Manual F below'],
    ],columns=['API 2000 reference','Selection input','Required output','App implementation'])
    st.dataframe(table,hide_index=True,use_container_width=True)
    st.caption('Table identifiers are based on API 2000 seventh-edition contents. Do not copy table values from an uncontrolled source; enter the project-verified lookup results.')
    method=st.radio('Annex A thermal entry method',['Direct verified thermal rates','Verified volume-based coefficients'],horizontal=True)
    if method=='Direct verified thermal rates':
        thermal_out=st.number_input('Annex A thermal outbreathing (m³/h)',0.0,1e10,0.0)
        thermal_in=st.number_input('Annex A thermal inbreathing (m³/h)',0.0,1e10,0.0)
    else:
        co=st.number_input('Approved outbreathing coefficient (1/h)',0.0,1e6,0.0,format='%.6f')
        ci=st.number_input('Approved inbreathing coefficient (1/h)',0.0,1e6,0.0,format='%.6f')
        thermal_out=co*volume
        thermal_in=ci*volume
    f1,f2=st.columns(2)
    with f1:
        fillfactor=st.number_input('Approved filling displacement multiplier',0.0,100.0,1.0)
        emptyfactor=st.number_input('Approved emptying displacement multiplier',0.0,100.0,1.0)
        F=st.number_input('Table 9 environmental factor F',0.0,1.0,1.0)
    with f2:
        qbase=st.number_input('Verified Table 3/4 unadjusted fire heat input (kW)',0.0,1e12,0.0)
        table7=st.number_input('Optional Table 7/8 emergency air-equivalent demand (Nm³/h)',0.0,1e12,0.0)
        st.caption('Table 7/8 value is a separate lookup, NOT automatically derived from the calculated vapor flow.')
    st.warning('Do not enter a Table 3/4 heat input already reduced by F and then apply F again. Confirm applicability of Table 7/8 to the liquid, tank pressure and chosen edition.')
with step4:
    st.subheader('Operating and fire scenarios')
    x,y=st.columns(2)
    with x:
        fill=st.number_input('Maximum liquid filling (m³/h)',0.0,1e9,80.0)
        empty=st.number_input('Maximum liquid withdrawal (m³/h)',0.0,1e9,100.0)
    with y:
        st.write('Thermal outbreathing:',f'{thermal_out:,.2f} m³/h')
        st.write('Thermal inbreathing:',f'{thermal_in:,.2f} m³/h')
    out=fillfactor*fill+thermal_out
    inward=emptyfactor*empty+thermal_in
    qfire=qbase*F
    mass=qfire*3600/latent
    vap=mass/mw*8.314462618*(t+273.15)/p
    v1,v2,v3=st.columns(3)
    v1.metric('Normal outbreathing',f'{out:,.1f} m³/h')
    v2.metric('Normal inbreathing',f'{inward:,.1f} m³/h')
    v3.metric('Adjusted fire heat input',f'{qfire:,.1f} kW')
    v4,v5,v6=st.columns(3)
    v4.metric('Fire vapor generation',f'{mass:,.1f} kg/h')
    v5.metric('Fire vapor at selected P,T',f'{vap:,.1f} m³/h')
    v6.metric('Table 7/8 lookup (if entered)',f'{table7:,.1f} Nm³/h')
    st.latex(r'Q_{out}=f_{fill}\,Q_{fill}+Q_{thermal,out}')
    st.latex(r'Q_{in}=f_{empty}\,Q_{empty}+Q_{thermal,in}')
    st.latex(r'Q_{fire}=F\,Q_{table},\qquad \dot m=3600Q_{fire}/\lambda')
    st.latex(r'\dot V_{vapor}=\frac{\dot m}{MW}\frac{RT}{P}')
    if thermal_out==0 or thermal_in==0: st.error('Annex A thermal breathing not populated: normal venting totals are incomplete unless zero has been justified.')
    if qbase==0: st.error('Fire heat input not populated: fire venting is not sized.')
with step5:
    st.subheader('Vendor-certified valve capacity screening')
    st.caption('Compare like-for-like flow bases and relieving conditions. Fire vapor m³/h must NOT be compared to certified air-equivalent Nm³/h without conversion.')
    v1,v2,v3=st.columns(3)
    with v1: pout=st.number_input('Pressure-side certified capacity (m³/h, matched basis)',0.0,1e12,0.0)
    with v2: pin=st.number_input('Vacuum-side certified capacity (m³/h, matched basis)',0.0,1e12,0.0)
    with v3: pe=st.number_input('Emergency certified capacity (Nm³/h air-equivalent)',0.0,1e12,0.0)
    def result(cap,req):
        if cap==0 or req==0: return 'NOT VERIFIED'
        return f"{'PASS' if cap>=req else 'FAIL'} · margin {(cap/req-1)*100:.1f}%"
    st.write('**Normal pressure:**',result(pout,out))
    st.write('**Normal vacuum:**',result(pin,inward))
    st.write('**Emergency air-equivalent:**',result(pe,table7))
    st.warning('These are capacity screens only. Check setpoints against tank MAWP/design vacuum, overpressure, relieving pressure, gas basis, flame-arrester and piping losses, and emergency capacity credited through normal vents.')
    rows=[('Tank tag',tag,''),('Chemical',chemical,''),('Tank type',kind,''),('Dimensions',dims,''),('Gross volume',volume,'m³'),('Fire wetted area',area,'m²'),('Liquid density',density,'kg/m³'),('Latent heat',latent,'kJ/kg'),('Vapor MW',mw,'kg/kmol'),('Vapor pressure',vp,'kPa abs'),('Normal outbreathing',out,'m³/h'),('Normal inbreathing',inward,'m³/h'),('Fire factor F',F,''),('Unadjusted fire heat',qbase,'kW'),('Adjusted fire heat',qfire,'kW'),('Fire vapor generation',mass,'kg/h'),('Fire vapor volume',vap,'m³/h at input P,T'),('Table 7/8 air equivalent',table7,'Nm³/h'),('Pressure capacity status',result(pout,out),''),('Vacuum capacity status',result(pin,inward),''),('Emergency capacity status',result(pe,table7),'')]
    report=pd.DataFrame(rows,columns=['Parameter','Value','Unit'])
    st.dataframe(report,hide_index=True,use_container_width=True)
    st.download_button('Download calculation report CSV',report.to_csv(index=False).encode(),file_name=f'{tag}_API2000_workbook.csv',mime='text/csv')
    st.caption(f'{project} | {edition} | Status: PRELIMINARY / NOT APPROVED')
