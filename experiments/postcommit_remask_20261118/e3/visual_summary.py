"""Join the frozen image-screen notes to the treatment mapping after review."""
from audit_trajectory import HERE, read, sha, write

def main():
    packet=HERE/'e3_visual_packet.json'
    notes=HERE/'e3_visual_assistant_observations.json'
    a=read(notes)
    key=read(HERE/'e3_visual_unblinding_key.json')
    public=read(packet)
    assert {p['review_id'] for p in public}==set(a['observations'])
    assert len({p['image_id'] for p in key})==len(key)==5
    rows=[]
    for row in key:
        note=a['observations'][row['review_id']]
        baseline=next(label for label,(view,arm,_) in row['mapping'].items() if arm=='No Repair')
        real=next(label for label,(view,arm,_) in row['mapping'].items()
                  if arm=='Repetition-aware Remask' and view=='Real Image')
        book=next(p for p in public if p['review_id']==row['review_id'])
        texts={c['label']:c['text'] for c in book['captions']}
        controls=[label for label in texts if label not in (baseline,real)]
        rows.append(dict(review_id=row['review_id'],image_id=row['image_id'],stratum=row['stratum'],
            baseline_label=baseline,real_label=real,real_wording_changed=texts[baseline]!=texts[real],
            control_wording_differs_from_real=sum(texts[label]!=texts[real] for label in controls),
            human_review_status='pending_review',**note))
    write(HERE/'e3_visual_review_results.json',dict(independent_images=len(rows),candidate_texts=20,
        review_scope='assistant direct image screen; no independent human scoring',
        human_reviewed_n=0,selection='first unused image per stratum in the existing frozen blind-panel order',
        anonymous_packet_sha256=sha(packet.read_bytes()),pre_unblinding_notes_sha256=sha(notes.read_bytes()),results=rows))

if __name__=='__main__':
    main()
