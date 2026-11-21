"""Apply the same lexical taxonomy to completed fixed-final500 reproductions."""
from collections import Counter
import csv
import json
from pathlib import Path
import tarfile
from e1 import HERE, ROOT, REFS, EOS, MASK, sha, read, dump, spans, write_csv, content_metrics

SRC = HERE / 'sources/coco500'
ARCHIVES = ROOT / 'reports/resource_changes/word_adjacent_20261116'
COCO500_ANALYSES = ROOT / 'reports/cotapp_lengths_20261115'
WORD = {64: 'reconnect_22372_20261116.tar.gz', 128: 'reconnect_22647_20261116.tar.gz',
        512: 'recovery93_22372/complete_20261117.tar.gz'}


def word_sources():
    for length, file in WORD.items():
        path=ARCHIVES/file
        with tarfile.open(path) as archive:
            matches=[name for name in archive.getnames() if name.endswith(f'L{length}/attempt1/combined500.jsonl')]
            assert len(matches)==1
            name=matches[0]
            marker=json.load(archive.extractfile(name.removesuffix('attempt1/combined500.jsonl')+'complete.json'))
            assert marker['n']==500 and marker['arm']=='Cache_WordAdjacentBan' and marker['formal_counted']
            raw=archive.extractfile(name).read()
            yield length,'Cache_WordAdjacentBan',raw,dict(source_archive=str(path.relative_to(ROOT)),
                archive_member=name,marker=marker,output_sha256=sha(raw))


def main():
    manifest=read(SRC/'source_manifest.json')
    sources=[]
    for item in manifest:
        length,method=item['length'],item['arm']
        raw=(SRC/f'L{length}_{method}.jsonl').read_bytes()
        assert item['n']==500 and sha(raw)==item['output_sha256']
        sources.append((length,method,raw,item))
    sources.extend(word_sources())
    flags_by_length={length:{r['arm']:r for r in read(COCO500_ANALYSES/f'L{length}_analysis.json')['results']}
                     for length in [64,128,512]}
    outputs=[];summaries=[];provenance=[];fixed_order=None
    metrics=['R1','R2','R3','Sentence','Word','Punctuation','sentence_adjacent','sentence_intervening','r3_without_complete_sentence']
    for length,method,raw,meta in sorted(sources,key=lambda source:(source[0],source[1])):
        lines=[json.loads(line) for line in raw.splitlines()]
        ids=[r['image'] for r in lines]
        assert len(ids)==len(set(ids))==500 and all(r['formal_counted'] for r in lines)
        if fixed_order is None:fixed_order=ids
        assert ids==fixed_order
        local=[]
        for index,row in enumerate(lines):
            text=row['text'];assert isinstance(text,str)
            token_ids=row['ids'];eos=token_ids.index(EOS) if EOS in token_ids else len(token_ids)
            assert 0<row['nfe']<=length and 0<=eos<=length and MASK not in token_ids[:eos]
            flags=content_metrics(text);events=spans(text);labels={e['type'] for e in events}-{None}
            assert all(flags[k]==any(e['kind']==k for e in events) for k in ['R1','R2','R3'])
            saved=row.get('content_metrics')
            if saved is not None:
                assert all(flags[k]==saved[k] for k in ['R1','R2','R3']), (length,method,index)
            if method=='Cache_WordAdjacentBan':assert not flags['R1']
            local.append(dict(dataset='COCO500_final',method=method,length=length,steps=length,block=length,
                index=index,image=row['image'],image_id=int(row['image'].split('_')[-1].split('.')[0]),
                actual_nfe=row['nfe'],effective_token_count=eos,output_sha256=meta['output_sha256'],
                R1=flags['R1'],R2=flags['R2'],R3=flags['R3'],Sentence='S' in labels,Word='W' in labels,Punctuation='P' in labels,
                sentence_adjacent=any(e['type']=='S' and e['boundary']=='adjacent' for e in events),
                sentence_intervening=any(e['type']=='S' and e['boundary']=='intervening_sentence' for e in events),
                r3_without_complete_sentence=flags['R3'] and 'S' not in labels,type_labels='+'.join(sorted(labels)),
                events_by_kind=json.dumps(Counter(e['kind'] for e in events)),
                W_role_hints=json.dumps(sorted({h for e in events for h in e.get('lexical_role_hints',[])})),
                repeat_coverage_R1_R2=flags['repeat_coverage_R1_R2']))
        summaries.append(dict(dataset='COCO500_final',method=method,length=length,steps=length,block=length,n=500,
            **{key:sum(r[key] for r in local) for key in metrics}))
        provenance.append(dict(length=length,method=method,source=meta))
        outputs.extend(local)
    write_csv(HERE/'e1_coco500_taxonomy.csv',outputs,list(outputs[0]))
    write_csv(HERE/'e1_coco500_summary.csv',summaries,list(summaries[0]))
    p2ids=set(read(REFS)['images']);overlap=set(fixed_order)&p2ids
    pairs=[]
    p2={(r['method'],r['image']):r for r in csv.DictReader((HERE/'e1_taxonomy.csv').open()) if r['steps']=='128'}
    for method in ['Vanilla','CoTA++']:
        replay={r['image']:r for r in outputs if r['length']==128 and r['method']==method}
        left={im:p2[method,im] for im in overlap}
        pairs.append(dict(method=method,L=128,B=128,steps=128,n=len(overlap),cohorts='COCO100 P2 → COCO500 fresh',
            changes={key:dict(before_positive=sum(left[im][key]=='True' for im in overlap),
                after_positive=sum(replay[im][key] for im in overlap),
                removed=sum(left[im][key]=='True' and not replay[im][key] for im in overlap),
                added=sum(left[im][key]!='True' and replay[im][key] for im in overlap)) for key in metrics[:6]}))
    dump(HERE/'e1_coco500_audit.json',dict(base_groups=len(manifest),additional_word_constraint_groups=len(WORD),
        samples=len(outputs),unique_images=len(fixed_order),expected_n_per_condition=500,
        fixed_order_sha256=sha(json.dumps(fixed_order).encode()),overlap_with_p2_n=len(overlap),
        overlap_image_names=sorted(overlap),lengths=[64,128,512],matching_config_descriptive_pairs=pairs,
        source_files=provenance,scope='lexical census only; original P5-V state panel remains COCO100',GPU_calls=0))
    print(len(outputs),'outputs',len(summaries),'conditions; overlap',len(overlap),flush=True)


if __name__=='__main__':main()
