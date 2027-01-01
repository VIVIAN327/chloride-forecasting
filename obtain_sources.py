"""Opt-in, digest-checked download of public model code to a PRIVATE stage only."""
import argparse,hashlib,io,json,urllib.request,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def fetch(url,limit):
    if not url.startswith(('https://raw.githubusercontent.com/','https://codeload.github.com/')):
        raise ValueError('Unexpected source host')
    with urllib.request.urlopen(url,timeout=60) as response:
        data=response.read(limit+1)
    if len(data)>limit:raise ValueError('Unexpected size')
    return data

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wq-mirror',action='store_true',help='Read the same pinned WaterQualityDL commit from its public fork')
    args=parser.parse_args()
    if not (ROOT/'PRIVATE_RUN').is_file():parser.error('Stage a private workspace first')
    records=json.loads((ROOT/'config/upstream_sources.json').read_text(encoding='utf8'))
    written={}
    mirror=None
    for row in records:
        if row['used']!='yes':continue
        target=ROOT/'upstream'/row['package']/row['path']
        if not target.resolve().is_relative_to(ROOT/'upstream'):raise ValueError('Invalid target')
        if target.is_file(): data=target.read_bytes()
        elif row['package']=='wqdl' and args.wq_mirror:
            if mirror is None:
                url='https://codeload.github.com/gomalhunzai/WaterQualityDL_datascarse/zip/'+row['commit']
                mirror=zipfile.ZipFile(io.BytesIO(fetch(url,12000000)))
            key='WaterQualityDL_datascarse-'+row['commit']+'/'+row['path']
            if mirror.getinfo(key).file_size!=int(row['bytes']):raise ValueError(key)
            data=mirror.read(key)
        else:
            data=fetch(row['url'],int(row['bytes']))
        if len(data)!=int(row['bytes']) or hashlib.sha256(data).hexdigest()!=row['sha256']:
            raise ValueError('Unexpected upstream bytes for '+row['path'])
        written[target]=data
    if len(written)!=9:raise ValueError('Expected nine original modules')
    for path,data in written.items():
        if not path.exists():
            path.parent.mkdir(exist_ok=True,parents=True)
            with path.open('xb') as stream:stream.write(data)
    print('Verified nine original modules in private upstream/. No code executed.')
if __name__=='__main__':main()
