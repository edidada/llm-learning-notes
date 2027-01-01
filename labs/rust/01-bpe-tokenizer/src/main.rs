//! Demo binary: train a tiny BPE tokenizer and show encode/decode.
use bpe_tokenizer::BpeTokenizer;

fn main() {
    let corpus = "low lower lowest low lower low low low \
                  the quick brown fox jumps over the lazy dog";
    let tok = BpeTokenizer::train(corpus, 270);
    println!(
        "[bpe] vocab_size={} merges={}",
        tok.vocab_len(),
        tok.num_merges()
    );

    let text = "low lower 你好";
    let ids = tok.encode(text);
    let decoded = tok.decode(&ids);
    println!("[bpe] text     = {}", text);
    println!("[bpe] ids      = {:?}", ids);
    println!("[bpe] decoded  = {}", decoded);
    assert_eq!(decoded, text);
}
