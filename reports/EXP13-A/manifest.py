"""Record the audit and source file checksums for the independent experiment."""
import json
from build import HERE, REPORTS, EXP4, EXP7, TOK_FILE, rows, sha, write_csv

def main():
    pre=REPORTS.parent/'experiments/postcommit_remask_20261118'
    assets=[]
    def record(experiment,path,units,coverage,use):
        assets.append(dict(source_experiment=experiment,path=str(path.relative_to(REPORTS.parent)),units=units,
                           availability=coverage,use=use,sha256=sha(path)))
    record('EXP4',EXP4/'EXP4_EXP6_REPORT.md','100 primary + 100 paired','Historical one-assistant fact review','Definitions')
    record('EXP4',EXP4/'atomic_mentions.jsonl','2149 fact/mention rows','Sentence char coordinates; token span MISSING except separate witnesses','Outcome label evidence only')
    record('EXP4',EXP4/'witness_facts.json','80 primary witness pairs and controls','Selected exact token coordinates aligned separately; partial mapping','Offline localization references')
    record('EXP5',EXP4/'paths.jsonl.gz','400 saved output/commit paths','Committed results present; full Virtual MISSING from local condensed file','Cross-check phenotypes and confidence provenance')
    record('EXP5',EXP4/'candidate_effects.csv','Historical first-seen candidate contrasts','Candidate selection and future-dependent evaluation stored','Historical independent comparison only')
    record('EXP6',EXP4/'cf_freeze.json','2 valid functional image probes; one unable to run','Counterfactual probe; spatial Key grid and hidden state MISSING','Mechanism context')
    record('EXP7',EXP7/'REPORT.md','80 representatives plus prior M0','Outcome-aligned evidence/retrospective 47/63','Mechanism and recall baseline')
    record('EXP7',EXP7/'exp7/retrospective.jsonl','80 image landmarks','77 aligned; 2 semantic and 1 R3 missing mappings','Never supplied to online scorer')
    record('EXP7',EXP7/'witness_replay.py','CPU archive reader','Historical retrospective lookup uses outcome coordinates','Verify measurement contract')
    record('EXP7',HERE/'native_projection.jsonl.gz','100 native / 21977 frames','Full current Virtual IDs, active eligibility, actual writes and active MASK predictions; full vocabulary logits, Hidden State and suffix confidence MISSING','Primary detector source; verified server SHA for every path')
    record('EXP8',EXP7/'exp8/history.csv','19x500','Terminal aligned IDs/text in local or reference archive; no complete uniform Virtual/MASK/commit stream for these conditions','Terminal-only cross-reference')
    record('EXP8',EXP7/'archive/final500_L512.jsonl','2500 native outputs','Terminal IDs and text, NFE; complete Virtual/MASK/online confidence MISSING','Not eligible for online replay')
    record('EXP8',EXP7/'exp8/frozen50.json','50 distinct from COCO100','No completed new online labels','Unavailable independent external panel')
    record('EXP9',EXP7/'exp9/frozen_states.jsonl','6 fixed states from COCO100','Fixed states and image SHA; QA task differs from original description','Review context only')
    record('EXP9',EXP7/'exp9/qa_22642_attempt1/results.jsonl','18 QA outputs','Different prompt, only 6 image identities','Keep separate')
    record('EXP10',EXP7/'manifest.json','Historical mechanism inventory','New diagnostics NOT_RUN; top-k visual Keys and grid MISSING','Keep status')
    record('EXP11',REPORTS/'EXP11/EXP11_REPORT.md','6 fixed states','Closed-block restrictions and same C/D sets; developmental images','Keep separate')
    record('EXP11',REPORTS/'EXP11/experiment_config.json','Native frozen ranges','Selected after previous review','No candidate oracle')
    record('EXP11',REPORTS/'EXP11/reconstruction_results.jsonl','Native and selected T2M branches','Multiple paths incomplete, differing intervention; continuous Virtual MISSING','Keep separate')
    record('EXP11',REPORTS/'EXP11/evidence/visual/results.jsonl','Image counterfactuals','Fixed-state distribution and outputs; no full online trajectory','Keep separate')
    record('EXP12',REPORTS/'EXP12/EXP12_REPORT.md','14 states, 7 continuation images, 2 visual','Overlaps EXP7; intervention conditions','Keep separate')
    record('EXP12',REPORTS/'EXP12/experiment_config.json','14 original frozen states','Native state SHA, actual spans; outcome-selected experimental conditions','Audit and cross-check only')
    record('EXP12',REPORTS/'EXP12/reconstruction_results.jsonl','35 branches','Native archival suffix reuse; branch records contain writes, full per-step Virtual/confidence MISSING','Reuse native parent once')
    record('EXP12',REPORTS/'EXP12/visual_counterfactual_results.jsonl','8 branches','Different images with same text; per-position first-round probes','Keep separate')
    record('PR0',pre/'PR0/plan.json','8 image development panel','0 image overlap with EXP7; 5 dev / 3 historical test','Report prior holdout evaluation only')
    record('PR0',pre/'PR0/pr0_early_detection_results.csv','Historical held-out results','Separate exact lexical event windows and observations','Use for protocol comparison')
    record('PR0',pre/'PR0/pr0_report.md','8 image panel','Historical image-level internal feature test; not a semantic whole-sentence study','No group pooling')
    record('PR1',pre/'PR1/frozen_panel.json','6 diagnostic images','0 overlap with EXP7; related to PR0 panel','Keep separate')
    record('PR1',pre/'PR1/pr1_report.md','6 diagnostic images','Fixed query/Attention and logit-lens comparisons; detector holdout equivalence MISSING','No new-protocol replication claim')
    record('EXP6',HERE/'attention_projection.jsonl.gz','100 images, sparse active query rows','Saved per-head region statistics; sample only selected active queries','Common-support visual ablation')
    record('EXP13-A',TOK_FILE,'LLaDA-V tokenizer','SHA matched to native server and EXP12 receipt','Frozen exact tokenizer')
    for name in ('embedding','nli'):
        record('EXP13-A',HERE/'models'/name/'receipt.json','1 fixed CPU encoder','Remote revision and file SHA','Runtime provenance')
    write_csv('data_manifest.csv',assets)
    coverage=[]
    for r in rows(HERE/'native_projection.jsonl.gz'):
        blank=sum(len(set(v['eligible'])-{s[0] for s in v['stats']}) for v in r['frames'])
        coverage.append(dict(image_id=r['image_id'],source_sha=r['sha'],image_sha=r['image_sha'],
                             frames=len(r['frames']),missing_active_confidence_entropy_positions=blank,
                             complete_vocabulary_logits='MISSING',hidden_states='MISSING',suffix_confidence_entropy='MISSING'))
    write_csv('source_integrity_by_image.csv',coverage)

if __name__=='__main__':main()
