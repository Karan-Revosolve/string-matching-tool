
import streamlit as st
import math
from collections import Counter
import Levenshtein
import jellyfish

class StringMatcher:
    
    @staticmethod
    def get_levenshtein_score(s1: str, s2: str) -> float:
        s1 = s1.lower().strip()
        s2 = s2.lower().strip()
        if not s1 and not s2:
            return 1.0
        
        dist = Levenshtein.distance(s1, s2)
        max_len = max(len(s1), len(s2))
        
        if max_len == 0:
            return 1.0
            
        return 1.0 - (dist / max_len)

    @staticmethod
    def get_jaro_winkler_score(s1: str, s2: str) -> float:
        s1 = s1.lower().strip()
        s2 = s2.lower().strip()
        return jellyfish.jaro_winkler_similarity(s1, s2)

    @staticmethod
    def get_cosine_similarity(s1: str, s2: str) -> float:
        s1 = s1.lower().strip()
        s2 = s2.lower().strip()
        
        if not s1 and not s2:
            return 1.0
            
        vec1 = Counter(s1.split())
        vec2 = Counter(s2.split())
        
        intersection = set(vec1.keys()) & set(vec2.keys())
        numerator = sum([vec1[x] * vec2[x] for x in intersection])
        
        sum1 = sum([vec1[x]**2 for x in vec1.keys()])
        sum2 = sum([vec2[x]**2 for x in vec2.keys()])
        denominator = math.sqrt(sum1) * math.sqrt(sum2)
        
        if not denominator:
            return 0.0
        return float(numerator) / denominator

    @staticmethod
    def _calculate_custom_match_score(word1: str, word2: str) -> float:
        len1 = len(word1)
        len2 = len(word2)
        min_len = min(len1, len2)
        max_len = max(len1, len2)
        
        if max_len == 0:
            return 1.0 if min_len == 0 else 0.0
            
        consecutive_matches = 0
        for i in range(min_len):
            if word1[i] == word2[i]:
                consecutive_matches += 1
            else:
                break
        
        return consecutive_matches / max_len

    @staticmethod
    def get_custom_score(s1: str, s2: str, debug: bool = False) -> float:
        s1 = s1.lower().strip()
        s2 = s2.lower().strip()
        
        if not s1 or not s2:
            return 0.0 if s1 != s2 else 1.0
        
        # Capture debug logs in a list if debug is True
        logs = []
        if debug:
            logs.append(f"Calculating Custom Score for: '{s1}' vs '{s2}'")

        words1 = s1.split()
        words2 = s2.split()
        
        if len(words1) >= len(words2):
            longest_list = words1
            shortest_list = words2
        else:
            longest_list = words2
            shortest_list = words1

        if debug:
            logs.append(f"Longest List: {longest_list}")
            logs.append(f"Shortest List: {shortest_list}")

        group_scores = []
        
        for i, long_word in enumerate(longest_list):
            if debug:
                logs.append(f"\nProcessing Word {i+1}: '{long_word}'")
            
            match_scores = []
            for short_word in shortest_list:
                score = StringMatcher._calculate_custom_match_score(long_word, short_word)
                match_scores.append(score)
                if debug:
                    logs.append(f"  - vs '{short_word}': {score*100:.2f}%")
            
            if match_scores:
                best_score = max(match_scores)
                group_scores.append(best_score)
                if debug:
                    logs.append(f"  => Best Match: {best_score*100:.2f}%")
            else:
                group_scores.append(0.0)
                if debug:
                     logs.append(f"  => No match found (0.00%)")
        
        if not group_scores:
            return 0.0, logs
        
        final_score = sum(group_scores) / len(group_scores)
        if debug:
            formatted_scores = [f"{s*100:.2f}%" for s in group_scores]
            logs.append(f"\nGroup Scores: {formatted_scores}")
            logs.append(f"Final Average Score: {final_score*100:.2f}%")
            
        return final_score, logs

# --- Streamlit App ---

st.set_page_config(page_title="String Matching Tester", page_icon="🔍")

st.title("Admin Tool: Name Matching Algorithms")
st.markdown("Test and verify how different algorithms score the similarity between two names.")

col1, col2 = st.columns(2)

with col1:
    name1 = st.text_input("Enter Name 1 (e.g. Database Name)", "Ramesh Kumar")

with col2:
    name2 = st.text_input("Enter Name 2 (e.g. Input Name)", "Ramesh Kmura")

threshold = st.slider("Verification Threshold (%)", 0, 100, 60) / 100.0

if st.button("Compare Names", type="primary"):
    st.divider()
    
    # Calculate Scores
    lev_score = StringMatcher.get_levenshtein_score(name1, name2)
    jaro_score = StringMatcher.get_jaro_winkler_score(name1, name2)
    cosine_score = StringMatcher.get_cosine_similarity(name1, name2)
    custom_score, logs = StringMatcher.get_custom_score(name1, name2, debug=True)

    # Display ResultsGrid
    c1, c2, c3, c4 = st.columns(4)
    
    def display_metric(col, label, score):
        status = "✅" if score >= threshold else "❌"
        col.metric(label=label, value=f"{score*100:.2f}%", delta=status)

    display_metric(c1, "Levenshtein", lev_score)
    display_metric(c2, "Jaro-Winkler", jaro_score)
    display_metric(c3, "Cosine (Words)", cosine_score)
    display_metric(c4, "Custom Algo", custom_score)

    st.divider()

    # Verification Result
    is_verified = custom_score >= threshold
    if is_verified:
        st.success(f"### ✅ Verification Result: VERIFIED (Score: {custom_score*100:.2f}%)")
    else:
        st.error(f"### ❌ Verification Result: NOT MATCHED (Score: {custom_score*100:.2f}%)")
    
    # Detailed Debug View
    with st.expander("See Detailed Calculation (Custom Algorithm)", expanded=True):
        for log in logs:
            st.text(log)
