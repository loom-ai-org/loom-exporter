    local tokens = inputs.tokens
    local top_k = inputs.top_k or 5
    encode(tokens)
    local fills = {}
    for i = 1, #tokens do
        if tokens[i] == MASK_ID then
            local row = i - 1 + MASK_ROW
            if row < 0 then
                error('this model predicts a masked word from the token before it, so a mask cannot be the '
                      .. 'first token: start with the [CLS] the tokenizer adds')
            end
            loom.run_subgraph_and_retain('mlm_head', {n_tokens = 1, n_past = 0},
                                         {hidden = {from = 'encoder', row = row, rows = 1}})
            local best = loom.top_k_row('mlm_head', 0, top_k)
            for j = 1, #best do fills[#fills + 1] = best[j] end
        end
    end
