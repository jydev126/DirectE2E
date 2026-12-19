"""One-time import of frozen arrays and signed row order, independent at read time."""
from pathlib import Path
import shutil

from .geometry import CACHE
from .io import ROOT, sha, read, save


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT/'release.json'
    if path.exists():
        raise FileExistsError(path)
    stage = Path(CACHE)
    geom = ROOT/'geometry'
    if geom.exists() and stage.exists():
        raise RuntimeError('Both staging and final geometry exist')
    source = geom if geom.exists() else stage
    manifest = read(source/'manifest.json')
    ident = read(source/'identity.json')
    assert manifest['passed'] and manifest['complete'] and manifest['frames'] == 103288
    assert manifest['binding'] == sha(source/'identity.json')
    assert ident['geometry'] == sha(Path(__file__).with_name('geometry.py'))
    assert ident['future'] == 'all_per_step' and len(manifest['shards']) == 404
    from .migration import SOURCE as cfg
    cache = Path(cfg['cache'])
    assert sha(cache/'identity.json') == ident['row_identity']
    rows = read(cache/'identity.json')
    save(ROOT/'rows.json', {k:rows[k] for k in ('tokens','splits')})
    files = {'rows.json': sha(ROOT/'rows.json')}
    def copy(src, name, digest):
        target = ROOT/name
        if not target.exists():
            temp = target.with_suffix('.partial')
            shutil.copyfile(src, temp)
            assert sha(temp) == digest
            temp.replace(target)
        assert not target.is_symlink() and sha(target) == digest
        files[name] = digest
    for k, digest in {**ident['frozen'], 'targets':ident['targets_sha256']}.items():
        copy(cache/(k+'.npy'), k+'.npy', digest)
    for split, digest in ident['manifests'].items():
        name = split+'_manifest.json'
        copy(Path(cfg['manifests'])/name, name, digest)
    copy(Path(cfg['index']), 'navtrain.sqlite', ident['index_sha256'])
    if source == stage:
        stage.rename(geom)
    save(path, dict(version='4.1', files=files, manifest=sha(geom/'manifest.json'),
                    geometry=manifest['binding'], stats=manifest['stats']['all']))
    print(path, sha(path), manifest['stats'])


if __name__ == '__main__':
    main()
