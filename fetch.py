import pandas as pd,os,sys
sys.path.insert(0,'.'); from tap import q
ids=pd.read_csv('resolved_objects.csv').source_id.tolist()
os.makedirs('obs',exist_ok=True)
for k in range(0,len(ids),300):
    out=f'obs/obs_{k:04d}.csv'
    if os.path.exists(out): continue
    lst=','.join(str(i) for i in ids[k:k+300])
    q(f"""SELECT source_id, transit_id, AVG(epoch) AS ep, AVG(ra) AS ra, AVG(dec) AS dec, AVG(x_gaia) AS xg, AVG(y_gaia) AS yg, AVG(z_gaia) AS zg,
      MAX(g_mag) AS g, MAX(g_mag_reduced) AS gr, MAX(phase_angle) AS alpha, MAX(angular_size) AS rho, MAX(angular_size_error) AS rho_err,
      AVG(position_angle_scan) AS pa_scan, MAX(bp_mag) AS bp, MAX(rp_mag) AS rp
      FROM gaiadr4.sso_observation WHERE source_id IN ({lst}) AND angular_size IS NOT NULL GROUP BY source_id, transit_id""",out)
    print(k,flush=True)
