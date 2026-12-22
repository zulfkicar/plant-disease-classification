import zipfile,collections,hashlib,json
from pathlib import Path
# Check duplicate source files across categories and sources independently of image transforms.
buckets=collections.defaultdict(list)
for archive in ('pv','field','earlyblt','lateblt','healthy'):
    with zipfile.ZipFile(archive+'.zip') as z:
        for info in z.infolist():
            f=info.filename
            if not f.lower().endswith(('.jpeg','.jpg','.png','.bmp','.webp')) or '__MACOSX' in f:continue
            if archive=='pv' and not f.startswith('raw/color/'):continue
            if archive=='field' and (len(f.split('/'))!=4 or f.split('/')[1] not in ('train','test')):continue
            group=archive+':'+(Path(f).parent.name if archive in ('pv','field') else 'potato')
            buckets[info.file_size,info.CRC].append((group,f))
conflicts=[rows for rows in buckets.values() if len({v[0] for v in rows})>1]
by_label=collections.Counter(tuple(sorted({v[0] for v in rows})) for rows in conflicts)
summary=dict(files=sum(map(len,buckets.values())),distinct_size_crc=len(buckets),across_label_candidates=len(conflicts),group_counts=[[list(k),v] for k,v in by_label.items()])
print(str(summary)[:750],flush=True)
Path('out/archive_check.json').write_text(json.dumps(summary))
