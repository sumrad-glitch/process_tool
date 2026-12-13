import math
import io
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(page_title='Control Valve Studio',page_icon='🎛️',layout='wide')
st.markdown('''<style>.block-container{padding-top:1.2rem;max-width:1450px}div[data-testid="stMetric"]{background:#102c40;border:1px solid #22536b;border-radius:12px;padding:12px}div[data-testid="stMetric"] *{color:#eef9ff!important}.stTabs [data-baseweb="tab"]{font-weight:700}</style>''',unsafe_allow_html=True)
st.title('🎛️ Control Valve Studio')
st.caption('HYSYS-inspired liquid, gas and steam control-valve sizing, reverse Cv capacity, travel curves and operating envelopes')
st.warning('PRELIMINARY engineering screening. Liquid, gas and steam modules are simplified IEC-style models, not certified sizing. Verify fluid properties, vendor factors and results against IEC 60534-2-1 / ISA-75.01.01 and manufacturer sizing software.')
with st.sidebar:
    st.header('Project / Valve')
    tag=st.text_input('Valve tag','FV-101')
    fluid=st.text_input('Liquid service','Water / chemical injection')
    mode=st.radio('Calculation mode',['Size Cv from flow','Back-calculate maximum flow'],index=0)
    st.divider()
    st.subheader('Fluid properties')
    rho=st.number_input('Density (kg/m³)',min_value=1.0,max_value=5000.0,value=850.0,step=10.0)
    pv=st.number_input('Vapor pressure Pv (bar abs)',min_value=0.0,max_value=10000.0,value=0.05,format='%.3f')
    pc=st.number_input('Critical pressure Pc (bar abs)',min_value=0.001,max_value=10000.0,value=35.0)
    st.divider()
    st.subheader('Valve / trim data')
    rated_cv=st.number_input('Rated Cv (100% open)',min_value=0.01,max_value=1e8,value=80.0)
    fl=st.number_input('Liquid pressure recovery factor FL',min_value=0.05,max_value=1.0,value=0.90,step=0.01)
    characteristic=st.selectbox('Inherent characteristic',['Equal percentage','Linear','Quick opening'])
    rangeability=st.number_input('Equal-percentage rangeability R',min_value=2.0,max_value=1000.0,value=50.0)
    st.caption('Rated Cv, FL and characteristic should be sourced from the selected vendor trim.')

sg=rho/999.016
ff=0.96-0.28*math.sqrt(min(pv/pc,1.0))

def evaluate(p1,p2,cv):
    dp=max(p1-p2,0.0)
    dpch=max(fl**2*(p1-ff*pv),0.0)
    effective=min(dp,dpch)
    # Kv = 0.865 Cv; liquid Q in m3/h, pressure drop in bar
    q=0.865*cv*math.sqrt(effective/sg) if effective>0 else 0.0
    return {'dp':dp,'dpch':dpch,'effective':effective,'flow':q,'choked':dp>=dpch and dp>0,'flashing':p2<=pv}

def frac(opening):
    x=np.clip(np.asarray(opening,dtype=float)/100.0,0,1)
    if characteristic=='Linear': return x
    if characteristic=='Quick opening': return np.sqrt(x)
    # normalized equal percentage approximation, exact endpoints 0 and 1
    return (np.power(rangeability,x)-1)/(rangeability-1)


# Built-in gas and steam sizing: no external compressible.py required
"""Preliminary IEC-style gas/steam sizing for Streamlit; not a certified sizing engine."""
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

R = 8.314462618  # kPa m3/(kmol K)

def gas_density(p_bara, t_c, mw, z):
    return p_bara * 100.0 * mw / (z * R * (t_c + 273.15))

def compressible_capacity(cv, p1, p2, density, gamma, xt, opening_factor=1.0):
    """kg/h, IEC-inspired gas expansion with Fp=1; upstream density kg/m3."""
    if not (p1 > p2 >= 0 and density > 0 and gamma > 1 and 0 < xt <= 1 and cv >= 0):
        raise ValueError('Invalid pressure, density, heat capacity ratio, xT or Cv')
    x = (p1-p2)/p1
    fgamma = gamma/1.40
    xcritical = min(fgamma * xt, 1.0)
    xs = min(x, xcritical)
    y = 1.0 - xs/(3.0*xcritical)
    # Cv -> Kv = 0.865 Cv; upstream-density formulation, dp in bar
    mass = 0.865 * cv * opening_factor * y * math.sqrt(xs*p1*999.016*density)
    return {'mass': mass, 'x': x, 'x_sizing': xs, 'xcritical': xcritical,
            'Y': y, 'choked': x >= xcritical}

def required_cv(target_mass, p1, p2, density, gamma, xt):
    one = compressible_capacity(1.0,p1,p2,density,gamma,xt)
    return target_mass / one['mass'] if one['mass'] > 0 else float('nan')

def render_compressible(rated_cv, characteristic, rangeability, frac, tag):
    st.subheader('Gas & Steam | Compressible Flow')
    st.caption('IEC/ISA-style preliminary screening with expansion factor Y and choked pressure ratio xT. Pressure inputs are absolute bar.')
    service = st.radio('Fluid service',['Gas','Steam'],horizontal=True,key='compressible_service')
    col1,col2,col3=st.columns(3)
    with col1:
        p1=st.number_input('Upstream P1 (bara)',0.01,1000.0,15.0,key='g_p1')
        p2=st.number_input('Downstream P2 (bara)',0.0,1000.0,8.0,key='g_p2')
        t=st.number_input('Upstream temperature (°C)',-200.0,1200.0,200.0 if service=='Steam' else 35.0,key='g_t')
    with col2:
        gamma=st.number_input('Cp/Cv ratio k',1.001,2.0,1.30,key='g_k')
        xt=st.number_input('Valve xT (vendor data)',0.01,1.0,0.70,key='g_xt')
        z=st.number_input('Gas compressibility Z',0.05,5.0,1.0,key='g_z')
    with col3:
        if service=='Gas':
            mw=st.number_input('Gas molecular weight (kg/kmol)',1.0,500.0,20.0,key='g_mw')
            density=gas_density(p1,t,mw,z)
            st.metric('Calculated upstream density',f'{density:,.3f} kg/m³')
        else:
            st.info('For steam, enter upstream density from steam tables / IAPWS-IF97 at the stated P1 and T. Do not assume ideal-gas density near saturation.')
            density=st.number_input('Steam density at P1,T (kg/m³)',0.001,1000.0,7.0,key='steam_rho')
            mw=18.01528
            st.caption('Check that the selected state is dry steam or superheated steam. Wet steam and two-phase flow are excluded.')
    st.markdown('#### Reverse calculation: Cv → maximum mass flow')
    a,b=st.columns(2)
    with a: cv=st.number_input('Cv available at 100% travel',0.001,1e7,float(rated_cv),key='g_cv')
    with b: travel=st.slider('Valve opening (%)',0,100,100,key='g_travel')
    if p1<=p2:
        st.error('P1 must exceed P2 for forward flow.')
        return
    if service=='Steam' and t<100:
        st.warning('Check steam phase at specified pressure and temperature; this may not be dry steam.')
    result=compressible_capacity(cv,p1,p2,density,gamma,xt,float(frac(travel)))
    full=compressible_capacity(cv,p1,p2,density,gamma,xt)
    a,b,c,d=st.columns(4)
    a.metric('Flow at selected travel',f"{result['mass']:,.1f} kg/h")
    b.metric('Max flow at 100% open',f"{full['mass']:,.1f} kg/h")
    c.metric('Expansion factor Y',f"{result['Y']:.3f}")
    d.metric('Critical x',f"{result['xcritical']:.3f}")
    st.write('**Flow regime:**', 'CHOKED' if result['choked'] else 'Non-choked')
    if result['choked']: st.warning('Choked compressible flow: lowering P2 further will not increase predicted flow at constant P1 and upstream state.')
    st.markdown('#### Forward sizing: Mass flow → required Cv')
    cases=pd.DataFrame({'Case':['Minimum','Normal','Maximum'],'Mass flow (kg/h)':[1000.0,3000.0,5000.0],
                        'P1 (bara)':[p1]*3,'P2 (bara)':[p2]*3,'Density (kg/m³)':[density]*3})
    edited=st.data_editor(cases,hide_index=True,num_rows='fixed',use_container_width=True,key='g_cases')
    rows=[]
    for _,r in edited.iterrows():
        try:
            target=float(r['Mass flow (kg/h)'])
            if target<0: raise ValueError('Negative flow')
            req=required_cv(target,float(r['P1 (bara)']),float(r['P2 (bara)']),float(r['Density (kg/m³)']),gamma,xt)
            ch=compressible_capacity(1,float(r['P1 (bara)']),float(r['P2 (bara)']),float(r['Density (kg/m³)']),gamma,xt)['choked']
            rows.append({'Case':r['Case'],'Mass flow (kg/h)':target,'Required Cv':req,'Rated Cv':rated_cv,'Capacity':'PASS' if req<=rated_cv else 'FAIL','Choked':ch})
        except (ValueError,TypeError,ZeroDivisionError):
            rows.append({'Case':r['Case'],'Mass flow (kg/h)':r['Mass flow (kg/h)'],'Required Cv':np.nan,'Rated Cv':rated_cv,'Capacity':'INVALID','Choked':None})
    output=pd.DataFrame(rows)
    st.dataframe(output,hide_index=True,use_container_width=True)
    travel_values=np.linspace(0,100,201)
    flow_curve=np.array([full['mass']*float(frac(v)) for v in travel_values])
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=travel_values,y=flow_curve,mode='lines',name='Mass flow',line=dict(color='#13b5ba',width=4)))
    fig.add_trace(go.Scatter(x=[travel],y=[result['mass']],mode='markers',name='Selected opening',marker=dict(color='#ff9b42',size=12)))
    fig.update_layout(title=f'{service}: {characteristic} inherent trim | fixed P1/P2',xaxis_title='Opening (%)',yaxis_title='Mass flow (kg/h)',height=360)
    st.plotly_chart(fig,use_container_width=True)
    st.download_button('Download gas/steam sizing CSV',output.to_csv(index=False).encode(),file_name=f'{tag}_{service.lower()}_sizing.csv',mime='text/csv')
    st.markdown(r'''**Calculation method (preliminary):**
    - $x=(P_1-P_2)/P_1$, $F_\gamma=k/1.4$, $x_s=\min(x,F_\gamma x_T)$.
    - $Y=1-x_s/(3F_\gamma x_T)$.
    - $\dot m\,[kg/h]=0.865\,C_v\,Y\sqrt{999.016\,\rho_1\,P_1\,x_s}$, with $P_1$ in bar and $\rho_1$ in kg/m³.
    - $C_{v,required}=\dot m_{target}/\dot m(C_v=1)$.
    - Gas density from $\rho_1=100P_1 MW/(ZRT)$ with $P_1$ in bar, $T$ in kelvin, $R=8.314462618$ kPa·m³/(kmol·K).

    **Limitations:** assumes Fp=1, no attached fittings, no Reynolds correction, constant upstream state, and fixed xT. Steam density must come from validated steam tables. This is not a full implementation of IEC 60534-2-1; verify numerical constants, expansion factor, xT and sizing against a licensed standard and vendor software. Excludes wet steam, multi-phase flow, aerodynamic noise, outlet Mach limits and pipe reducers.''')

sizing, reverse, curves, gassteam, report=st.tabs(['01  Liquid sizing','02  Liquid reverse Cv → Flow','03  Valve characteristic','04  Gas & Steam','05  Engineering report'])
with sizing:
    st.subheader('Operating envelope')
    st.caption('All pressures below are **absolute bar**. Cv uses US gallons per minute at 1 psi convention. Flow is actual liquid m³/h.')
    defaults=pd.DataFrame({'Case':['Minimum','Normal','Maximum'],'Flow (m³/h)':[25.0,65.0,100.0],'P1 (bar abs)':[12.0,11.0,10.0],'P2 (bar abs)':[8.0,7.0,6.0]})
    cases=st.data_editor(defaults,num_rows='fixed',hide_index=True,use_container_width=True,key='cases')
    results=[]
    for _,r in cases.iterrows():
        p1=float(r['P1 (bar abs)']);p2=float(r['P2 (bar abs)']);q=float(r['Flow (m³/h)'])
        valid=p1>p2>=0 and q>=0 and p1>pv
        e=evaluate(p1,p2,rated_cv) if valid else None
        req=q/(0.865*math.sqrt(e['effective']/sg)) if valid and e['effective']>0 else float('nan')
        opening=float(np.interp(req/rated_cv,frac(np.linspace(0,100,10001)),np.linspace(0,100,10001))) if np.isfinite(req) and req<=rated_cv else float('nan')
        results.append({'Case':r['Case'],'Required flow (m³/h)':q,'ΔP actual (bar)':p1-p2,'ΔP choked (bar)':e['dpch'] if e else np.nan,'Cv required':req,'Cv rated':rated_cv,'Estimated travel (%)':opening,'Flow regime':('INVALID' if not valid else 'FLASHING' if e['flashing'] else 'CHOKED' if e['choked'] else 'Non-choked'),'Capacity':('PASS' if np.isfinite(req) and req<=rated_cv else 'FAIL')})
    out=pd.DataFrame(results)
    st.dataframe(out.style.format({'ΔP actual (bar)':'{:.2f}','ΔP choked (bar)':'{:.2f}','Cv required':'{:.2f}','Cv rated':'{:.2f}','Estimated travel (%)':'{:.1f}'}),use_container_width=True,hide_index=True)
    valid_cv=out['Cv required'].replace([np.inf,-np.inf],np.nan).dropna()
    maxcv=float(valid_cv.max()) if not valid_cv.empty else 0.0
    a,b,c=st.columns(3)
    a.metric('Governing required Cv',f'{maxcv:,.2f}')
    b.metric('Installed rated Cv',f'{rated_cv:,.2f}')
    c.metric('Rated / required',f'{rated_cv/maxcv:.2f} ×' if maxcv>0 else 'N/A')
    fig=go.Figure()
    fig.add_trace(go.Bar(x=out['Case'],y=out['Cv required'],name='Required Cv',marker_color='#12b8b0'))
    fig.add_hline(y=rated_cv,line_dash='dash',line_color='#f59e0b',annotation_text='Rated Cv')
    fig.update_layout(title='Required Cv by operating case',yaxis_title='Cv',height=320,margin=dict(t=45,b=20))
    st.plotly_chart(fig,use_container_width=True)
    if (out['Flow regime']=='FLASHING').any(): st.error('Flashing flagged (P2 ≤ Pv). This single-phase liquid sizing screen is NOT valid for final valve selection.')
    elif (out['Flow regime']=='CHOKED').any(): st.warning('Choked liquid flow predicted. ΔP is limited for capacity calculations; check cavitation damage and vendor trim.')
    if (out['Flow regime']=='INVALID').any(): st.error('One or more cases have invalid pressures/flow or upstream pressure below vapor pressure.')
    st.info('Travel is an *inherent* characteristic estimate at the specified ΔP. Installed characteristic, control authority, leakage and actuator limitations are not modeled.')
with reverse:
    st.subheader('How much liquid can this Cv pass?')
    l,r=st.columns(2)
    with l:
        p1r=st.number_input('Upstream pressure P1 (bar abs)',min_value=0.001,max_value=1e5,value=12.0,key='p1r')
        p2r=st.number_input('Downstream pressure P2 (bar abs)',min_value=0.0,max_value=1e5,value=7.0,key='p2r')
    with r:
        selected_open=st.slider('Valve opening (%)',0,100,100,1)
        selected_cv=st.number_input('Cv to evaluate (defaults to rated Cv)',min_value=0.01,max_value=1e8,value=float(rated_cv),key='selected_cv')
    if p2r>=p1r: st.error('P2 must be lower than P1.'); rev=None
    elif p1r<=pv: st.error('Upstream liquid pressure must exceed vapor pressure.'); rev=None
    else:
        cvopen=selected_cv*float(frac(selected_open))
        rev=evaluate(p1r,p2r,cvopen)
        full=evaluate(p1r,p2r,selected_cv)
        a,b,c,d=st.columns(4)
        a.metric('Flow at selected opening',f"{rev['flow']:,.2f} m³/h")
        b.metric('Maximum at 100% open',f"{full['flow']:,.2f} m³/h")
        c.metric('Effective Cv',f'{cvopen:,.2f}')
        d.metric('ΔP used for sizing',f"{rev['effective']:,.3f} bar")
        st.write('**Regime:**', 'Flashing / invalid for final sizing' if rev['flashing'] else 'Liquid choked' if rev['choked'] else 'Non-choked liquid')
        if rev['flashing']: st.error('P2 ≤ Pv: flashing is possible. Reported flow is only a single-phase screening estimate.')
        if rev['choked']: st.warning('Additional downstream pressure reduction does not increase predicted liquid capacity in this simplified model.')
        if mode=='Back-calculate maximum flow': st.success(f"With Cv = {selected_cv:g} at 100% opening, the estimated capacity is {full['flow']:,.2f} m³/h for the stated pressures and fluid.")
with curves:
    st.subheader('Interactive inherent flow characteristic')
    op=np.linspace(0,100,201)
    coeff=frac(op)
    p1c=st.number_input('Curve upstream P1 (bar abs)',min_value=0.001,value=12.0)
    p2c=st.number_input('Curve downstream P2 (bar abs)',min_value=0.0,value=7.0)
    if p1c>p2c and p1c>pv:
        q100=evaluate(p1c,p2c,rated_cv)['flow']
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=op,y=q100*coeff,mode='lines',name='Flow (m³/h)',line=dict(color='#0ea5e9',width=4)))
        fig.add_trace(go.Scatter(x=[selected_open],y=[q100*float(frac(selected_open))],mode='markers',name='Selected opening',marker=dict(color='#f97316',size=13)))
        fig.update_layout(title=f'{characteristic} trim | fixed ΔP and fluid properties',xaxis_title='Valve opening (%)',yaxis_title='Liquid flow (m³/h)',height=440,margin=dict(t=50,b=25))
        st.plotly_chart(fig,use_container_width=True)
        st.caption('Flow curve is calculated at fixed upstream/downstream pressures, not a complete installed system characteristic.')
    else: st.error('Enter P1 > P2 and P1 > Pv for the flow curve.')
with gassteam:
    render_compressible(rated_cv,characteristic,rangeability,frac,tag)
with report:
    st.subheader('Calculation basis and export')
    st.latex(r'K_v=Q\sqrt{SG/\Delta P_{sizing}}\qquad C_v=K_v/0.865')
    st.latex(r'F_F=0.96-0.28\sqrt{P_v/P_c}')
    st.latex(r'\Delta P_{choked}=F_L^2(P_1-F_F P_v)')
    st.latex(r'Q_{max}=0.865\,C_v\sqrt{\min(\Delta P,\Delta P_{choked})/SG}')
    st.markdown('**Assumptions:** SG = density / 999.016 kg/m³; absolute pressures in bar; ΔP in bar; Cv is US-gpm/psi convention; no reducers, viscous correction or piping interaction. Equal-percentage and quick-opening curves are illustrative normalized approximations, not vendor trim data.')
    st.dataframe(out,hide_index=True,use_container_width=True)
    buffer=io.BytesIO()
    with pd.ExcelWriter(buffer,engine='openpyxl') as writer:
        out.to_excel(writer,sheet_name='Operating Cases',index=False)
        pd.DataFrame([{'Valve tag':tag,'Fluid':fluid,'Density kg/m3':rho,'Pv bar abs':pv,'Pc bar abs':pc,'Rated Cv':rated_cv,'FL':fl,'Characteristic':characteristic,'Rangeability':rangeability,'Calculation basis':'Preliminary liquid IEC-style, Fp=FR=1'}]).to_excel(writer,sheet_name='Design Basis',index=False)
    st.download_button('⬇️ Download Excel calculation workbook',data=buffer.getvalue(),file_name=f'{tag}_control_valve_sizing.xlsx',mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    st.markdown('**References:** [IEC 60534-2-1 official publication](https://webstore.iec.ch/en/publication/2461) · [Emerson Fisher valve sizing overview](https://www.emerson.com/en/final-control/catalog/products-and-software/valves/control-valves/control-valves-sizing)')
