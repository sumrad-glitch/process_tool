import math
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Tank Venting & PVRV | API 2000", page_icon="🔥", layout="wide")
st.title("Tank Venting & PVRV Sizing Workbench")
st.caption("API 2000 Annex A normal-venting worksheet + fire exposure screening | Engineering review required")
st.warning("Preliminary engineering tool, NOT a certified API 2000 calculation or valve sizing certificate. Verify Annex A coefficients/tables, applicability, standard edition, fire factors and vendor-certified capacities against your controlled copy of API 2000 and project criteria.")

with st.sidebar:
    st.header("Project basis")
    project=st.text_input("Project", "Tank venting study")
    tag=st.text_input("Tank tag", "TK-001")
    method=st.selectbox("Normal venting basis", ["Annex A: project-entered thermal rates", "Annex A: project-entered coefficients"])
    st.markdown("**All flow outputs use m³/h at the entered reference state unless otherwise noted.**")
    st.caption("Annex A lookup values are deliberately not prepopulated; enter verified values from the licensed standard.")

c1,c2,c3=st.columns(3)
with c1:
    st.subheader("Tank geometry")
    shape=st.selectbox("Tank shape",["Vertical cylindrical", "Horizontal cylindrical"])
    diameter=st.number_input("Diameter (m)",min_value=0.01,value=8.0,step=0.5)
    length=st.number_input("Shell height / horizontal length (m)",min_value=0.01,value=6.0,step=0.5)
    level=st.number_input("Maximum liquid level / wetted height (m)",min_value=0.0,value=5.5,step=0.5)
    override=st.checkbox("Override fire wetted area")
    custom_area=st.number_input("Verified fire wetted area (m²)",min_value=0.0,value=100.0) if override else None
with c2:
    st.subheader("Operating rates")
    fill=st.number_input("Maximum filling rate (m³/h)",min_value=0.0,value=80.0)
    empty=st.number_input("Maximum emptying rate (m³/h)",min_value=0.0,value=100.0)
    fill_factor=st.number_input("Annex A liquid filling outbreathing multiplier",min_value=0.0,value=1.0,step=0.1,help="Confirm applicability and value from controlled Annex A.")
    empty_factor=st.number_input("Annex A liquid emptying inbreathing multiplier",min_value=0.0,value=1.0,step=0.1)
    if method.endswith("thermal rates"):
        thermal_out=st.number_input("Verified Annex A thermal outbreathing (m³/h)",min_value=0.0,value=0.0)
        thermal_in=st.number_input("Verified Annex A thermal inbreathing (m³/h)",min_value=0.0,value=0.0)
    else:
        a_out=st.number_input("Verified thermal out coefficient (h⁻¹)",min_value=0.0,value=0.0,format="%.5f")
        a_in=st.number_input("Verified thermal in coefficient (h⁻¹)",min_value=0.0,value=0.0,format="%.5f")
with c3:
    st.subheader("Fire case and PVRV")
    F=st.number_input("Verified fire environmental factor F",min_value=0.0,max_value=1.0,value=1.0,step=0.05)
    latent=st.number_input("Latent heat of vaporization (kJ/kg)",min_value=0.01,value=350.0)
    mw=st.number_input("Vapor molecular weight (kg/kmol)",min_value=0.01,value=72.0)
    t_ref=st.number_input("Vapor reference temperature (°C)",min_value=-273.0,value=0.0)
    p_ref=st.number_input("Vapor reference absolute pressure (kPa)",min_value=0.01,value=101.325)
    rated_out=st.number_input("PVRV certified pressure capacity (m³/h at matching basis)",min_value=0.0,value=0.0)
    rated_in=st.number_input("PVRV certified vacuum capacity (m³/h at matching basis)",min_value=0.0,value=0.0)
    rated_fire=st.number_input("Emergency device certified vapor capacity (m³/h at matching basis)",min_value=0.0,value=0.0)

volume=math.pi*diameter**2/4*length
if shape=="Vertical cylindrical":
    wetted=math.pi*diameter*min(level,length,9.14)
else:
    # conservative cylindrical shell estimate, not a full horizontal head geometry calculation
    wetted=math.pi*diameter*length*min(level/diameter,1.0)
if override: wetted=custom_area
if method.endswith("coefficients"):
    thermal_out=a_out*volume
    thermal_in=a_in*volume
normal_out=fill_factor*fill+thermal_out
normal_in=empty_factor*empty+thermal_in

# API 2000 fire heat input piecewise screening correlation, area in ft2 and Q in BTU/h.
# At high area the branch depends on tank design pressure; user must review the branch.
area_ft2=wetted*10.7639104167
if area_ft2 < 200: q_btu=20000*area_ft2
elif area_ft2 < 1000: q_btu=199300*area_ft2**0.566
elif area_ft2 < 2800: q_btu=963400*area_ft2**0.338
else: q_btu=14.09e6
q_kw=q_btu*0.00029307107*F
mass=q_kw*3600/latent
vapor_kmol=mass/mw
vapor_vol=vapor_kmol*8.314462618*(t_ref+273.15)/p_ref

st.divider()
if level>length and shape=="Vertical cylindrical": st.error("Liquid level exceeds shell height; correct geometry before use.")
if shape=="Horizontal cylindrical": st.error("Horizontal tank wetted area is a rough shell-only placeholder; enter an independently calculated wetted area including applicable heads and fire-height restrictions.")
if area_ft2>=2800: st.warning("Fire heat-input plateau assumes a low-design-pressure tank (≤1 psig). For higher design pressures, this branch is not applicable. Check the controlled standard before use.")
if thermal_in==0 or thermal_out==0: st.info("Thermal rate is zero. Confirm Annex A values have been entered before using results for sizing.")
if rated_out==0 or rated_in==0: st.info("Enter certified PVRV pressure/vacuum capacities at the applicable relieving conditions to assess suitability.")

st.subheader("Calculated loads")
a,b,c,d=st.columns(4)
a.metric("Tank geometric volume",f"{volume:,.1f} m³")
b.metric("Normal outbreathing",f"{normal_out:,.1f} m³/h")
c.metric("Normal inbreathing",f"{normal_in:,.1f} m³/h")
d.metric("Fire heat absorbed",f"{q_kw:,.1f} kW")
a,b,c=st.columns(3)
a.metric("Fire wetted area",f"{wetted:,.1f} m²")
b.metric("Fire vapor generation",f"{mass:,.1f} kg/h")
c.metric("Fire vapor volume (NOT air equivalent)",f"{vapor_vol:,.1f} m³/h")

rows=[
("Liquid fill outbreathing",fill_factor*fill,"m³/h"),
("Thermal outbreathing",thermal_out,"m³/h"),
("Total normal pressure demand",normal_out,"m³/h"),
("Liquid emptying inbreathing",empty_factor*empty,"m³/h"),
("Thermal inbreathing",thermal_in,"m³/h"),
("Total normal vacuum demand",normal_in,"m³/h"),
("Fire wetted area",wetted,"m²"),
("Fire heat absorbed",q_kw,"kW"),
("Fire vapor mass rate",mass,"kg/h"),
("Fire vapor volumetric rate at reference P,T",vapor_vol,"m³/h")]
df=pd.DataFrame(rows,columns=["Parameter","Value","Unit"])
st.subheader("Calculation breakdown")
st.dataframe(df,hide_index=True,use_container_width=True)

st.subheader("Capacity screening")
def check(cap,req):
    if cap<=0: return "NOT CHECKED: enter certified capacity"
    return f"{'PASS' if cap>=req else 'FAIL'} | margin {(cap/req-1)*100:.1f}%" if req>0 else "No calculated load"
st.write(f"**PVRV pressure:** {check(rated_out,normal_out)}")
st.write(f"**PVRV vacuum:** {check(rated_in,normal_in)}")
st.write(f"**Emergency vapor capacity:** {check(rated_fire,vapor_vol)}")
st.caption("Fire capacity check is valid ONLY if the vendor capacity is stated as actual vapor flow at identical reference/relieving conditions. Do not compare air-equivalent and vapor flow directly. Fire and normal loads are separate scenarios; assess combined relief device availability and credited capacities per the design basis.")

with st.expander("Equations, assumptions and exclusions",expanded=True):
    st.markdown(r"""
- Tank volume (vertical cylinder): $V=\pi D^2 H/4$.
- Normal pressure: $Q_{out}=f_{fill}Q_{fill}+Q_{thermal,out}$.
- Normal vacuum: $Q_{in}=f_{empty}Q_{empty}+Q_{thermal,in}$.
- Fire: $\dot m=Q_{fire}(kW)\times3600/\lambda(kJ/kg)$.
- Vapor at reference state (ideal gas): $\dot V=\dot m/MW\times RT/P$.
- Vertical fire wetted shell area: $A=\pi D\min(h_{liquid},H,9.14\,m)$, excluding roof/bottom; validate per project configuration.
- Fire heat input uses a published API 2000 screening piecewise correlation with area converted to ft². The >2800 ft² branch assumes design pressure ≤1 psig. Confirm equations, pressure-dependent branches and environmental factor in the licensed standard.
- Annex A thermal values and liquid-movement multipliers must be entered from a controlled, verified design basis; no automatic Annex A table interpolation is claimed.
- Excluded: flashing feed, gas blowby, regulator failure, nitrogen blanketing, steam-out, chemical reaction, special tank geometries, flame arrester losses, relieving-pressure effects, certified vent sizing and fire-case air-equivalent conversion.
""")

csv=df.to_csv(index=False).encode()
st.download_button("Download calculation CSV",csv,file_name=f"{tag}_venting_calculation.csv",mime="text/csv")
st.caption(f"Calculation record: {project} | {tag} | Review status: PRELIMINARY")
