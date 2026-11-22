#include "swipe_decoder/beam_search.hpp"
#include "swipe_decoder/trie.hpp"
#include <algorithm>
#include <string>
#include <unordered_map>
using namespace swipe_decoder;

struct State {
    Trie trie;
    TrieBeamSearch decoder;
    std::unordered_map<std::string,int> ids;
    State(std::string letters, int n, const ScoringParams &s):
        trie(letters), decoder(100, s, n) {
        decoder.set_single_mode(true);
    }
};
extern "C" {
State* setup(const char *letters, int n) {
    ScoringParams s;
    s.gamma = 0.105;
    s.lambda = 0.05;
    s.beta = 2.488;
    s.gamma_prune = 0.186;
    s.beta_prune = 1.139;
    return new State(letters,n,s);
}
void add(State *s, const char *word, int idx, float freq) {
    s->trie.insert(word, freq, true);
    s->ids[word]=idx;
}
int rankwords(State *s,const float* logits, int* ids,float* scores) {
    std::vector<DecodedWord> decoded;
    s->decoder.decode_with_scores(s->trie.itrie(),decoded,logits,32);
    s->decoder.finish_decode(decoded,100);
    for (size_t k=0; k<decoded.size();k++) {
        auto found=s->ids.find(decoded[k].word);
        if(found==s->ids.end())return -1;
        ids[k]=found->second;
        scores[k]=decoded[k].ctc_score;
    }
    return decoded.size();
}
void release(State* s){delete s;}
}
