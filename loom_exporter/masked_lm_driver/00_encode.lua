-- ===== A masked language model: fill the [MASK]s, or hand back the encoder's rows (loom.cpp ADR-151). =====
--
--   infer{tokens = ids [, top_k = 5]}  for each MASK_ID in `tokens`, in order, the `top_k` likeliest ids
--                                      as (id, probability) pairs, best first: one flat array,
--                                      2 * top_k numbers per mask.
--   embed{tokens = ids}                the encoder's last hidden state, row-major: one row per token.
--
-- MASK_ROW says which row of the encoder predicts a masked word: 0, the mask's own, or -1, the one before
-- it, for a model retrained from a causal one that kept its one-token offset. Measured at export.
--
-- The head is a graph of its own and runs on the masked rows only. It is the widest matrix in the file
-- (hidden x vocabulary), and a sentence with one mask needs one row of it, not one per token.

local function encode(tokens)
    loom.run_subgraph_and_retain('encoder', {n_tokens = #tokens, n_past = 0},
                                 {tokens = tokens, position_ids = loom.range(0, #tokens)})
end

function embed(inputs)
    encode(inputs.tokens)
    return (loom.get_output('encoder', 1))
end
