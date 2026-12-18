"""Download all inputs. Run once from the repository root (internet access to gea.esac.esa.int,
a VizieR server and minplanobs.org is needed). Re-creates resolved_objects.csv, obs/, spins_full.csv,
dr4_binary_cands.csv and lit/. Uses the asynchronous TAP helper in tap.py (the archive is often busy)."""
import os, subprocess, urllib.request, zipfile, io
import pandas as pd
from tap import q

# 1. every SSO with at least one transit whose angular size exceeds 5 sigma
q("""SELECT o.source_id, s.number_mp, s.denomination AS name, s.type, COUNT(DISTINCT o.transit_id) AS ntr,
     AVG(o.angular_size / o.angular_size_error) AS mean_snr
     FROM gaiadr4.sso_observation AS o JOIN gaiadr4.sso_source AS s ON o.source_id = s.source_id
     WHERE o.angular_size > 5 * o.angular_size_error
     GROUP BY o.source_id, s.number_mp, s.denomination, s.type""", 'resolved_objects.csv')
# 2. per-transit data for those objects
subprocess.run(['python3', 'fetch.py'], check=True)
# 3. DR4 photometric spin solutions
ids = ','.join(str(int(n)) for n in pd.read_csv('resolved_objects.csv').number_mp.dropna().unique())
q(f"""SELECT number_mp, denomination, spin_period, pole_long, pole_lat, pole_long2, pole_lat2, ba_ratio, ca_ratio,
     ba_ratio2, ca_ratio2, phi0, ref_epoch_phot, phot_inversion_flags, extrapolated_mag, taxonomic_class
     FROM gaiadr4.sso_source WHERE number_mp IN ({ids})""", 'spins_full.csv')
# 4. DR4 astrometric binary candidates
q("""SELECT number_mp, COUNT(*) AS nmod, AVG(average_rel_separation) AS sep, AVG(k1) AS k1
     FROM gaiadr4.astrometric_satellite_phys_model GROUP BY number_mp""", 'dr4_binary_cands.csv')
# 5. literature catalogues (VizieR, tab-separated) and the LCDB spin-axis table
os.makedirs('lit', exist_ok=True)
for cat in ['J/A+A/654/A56', 'J/ApJ/741/68', 'J/PASJ/63/1117', 'J/A+A/675/A24']:
    # the files in lit/ were retrieved from the VizieR mirror vizier.idia.ac.za; any VizieR mirror returns the same tables
    url = f'https://vizier.idia.ac.za/viz-bin/asu-tsv?-source={cat}&-out.max=unlimited&-out.all=1'
    urllib.request.urlretrieve(url, 'lit/' + cat.replace('/', '_').replace('+', '_') + '.tsv')
z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen('https://minplanobs.org/MPInfo/datazips/LCLIST_PUB_CURRENT.zip').read()))
raw = z.read('lc_spinaxis_pub.txt')
if b'GENERATED: Oct 01, 2023' in raw[:300]:
    open('lit/lcdb_spinaxis_oct2023.txt', 'wb').write(raw)
else:  # the paper uses the October 2023 release (included in lit/); do not overwrite it with a later one
    open('lit/lcdb_spinaxis_current.txt', 'wb').write(raw)
    print('NOTE: the current LCDB is not the October 2023 release used in the paper; saved as lit/lcdb_spinaxis_current.txt')
