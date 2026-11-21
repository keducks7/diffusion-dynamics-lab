"""CPU contract fixtures verify tracing of simultaneous commits and actual T2T edits."""
import unittest,torch
from common import NativeTrace
def generate_with_embeds(state):
    inputs_embeds=torch.zeros(1,1,1);gen_length=4;num_block=0
    x=torch.tensor([[0,9,9,9,9]]);x0=torch.tensor([[0,2,2,3,4]])
    x0_p=torch.full((1,5),.8);confidence=x0_p
    for positions in [[1,2],[3,4]]:
        state.forward();transfer_index=torch.zeros_like(x,dtype=torch.bool);transfer_index[0,positions]=True
        x[transfer_index] = x0[transfer_index]
        assert x.shape==(1,5)
    return x
def generate(state):
    cur_x=torch.full((1,4),9,dtype=torch.long);block_start_pos=0;prompt_length=0;current_window_end=4;gen_length=4;num_block=0;post_steps=0
    for iteration in [0,1]:
        state.forward();old_block_tokens=cur_x.clone();active_block_mask=cur_x==9
        active_logits=torch.zeros(1,4,10);x0=torch.tensor([[2,2,2,2]]) if iteration==0 else torch.tensor([[3,2,2,2]])
        x0_p=torch.full((1,4),.8);editable_positions=~active_block_mask
        mask_transfer_index=active_block_mask.clone();editing_transfer_index=editable_positions & (x0!=old_block_tokens)
        final_transfer_index=mask_transfer_index | editing_transfer_index
        if final_transfer_index.any():
            cur_x[:, -4:][final_transfer_index] = x0[final_transfer_index]
        if active_block_mask.sum() == 0 and not editing_transfer_index.any():
            break
    return cur_x
class TraceContracts(unittest.TestCase):
    def test_parallel_commit_no_mutation(self):
        ref=generate_with_embeds(NativeTrace('p2'));trace=NativeTrace('p2')
        with trace:out=generate_with_embeds(trace)
        self.assertTrue(torch.equal(ref,out));self.assertEqual(len(trace.rows),2)
        self.assertEqual(trace.rows[0]['positions'],[0,1]);self.assertEqual(trace.rows[0]['before'],[9]*4);self.assertEqual(trace.rows[-1]['after'],[2,2,3,4])
    def test_t2t_changes_and_mask_fills_not_confused(self):
        ref=generate(NativeTrace('p3'));trace=NativeTrace('p3')
        with trace:out=generate(trace)
        self.assertTrue(torch.equal(ref,out));self.assertEqual(trace.nfe,2);self.assertEqual(len(trace.rows),2)
        self.assertEqual(trace.rows[0]['edits'],[]);self.assertEqual(trace.rows[1]['edits'][0]['position'],0)
        self.assertEqual(trace.rows[1]['edits'][0]['old'],2);self.assertEqual(trace.rows[1]['edits'][0]['new'],3);self.assertEqual(trace.rows[1]['after'],[3,2,2,2]);self.assertEqual(len(trace.rows[1]['old_token_confidence']),4)
if __name__=='__main__':unittest.main()
