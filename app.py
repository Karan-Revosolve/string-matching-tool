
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
    def get_custom_score(s1: str, s2: str, debug: bool = False):
        s1 = s1.lower().strip()
        s2 = s2.lower().strip()
        
        if not s1 or not s2:
            return (0.0, None) if s1 != s2 else (1.0, None)
        
        words1 = s1.split()
        words2 = s2.split()
        
        # Determine Longest vs Shortest list
        if len(words1) >= len(words2):
            longest_list = words1
            shortest_list = words2
        else:
            longest_list = words2
            shortest_list = words1

        group_scores = []
        matrix_rows = []

        # Iterate through words in the longest sentence
        for long_word in longest_list:
            row_data = {}
            match_scores = []
            
            # Compare against every word in shortest list
            for short_word in shortest_list:
                score = StringMatcher._calculate_custom_match_score(long_word, short_word)
                match_scores.append(score)
                row_data[short_word] = score
            
            # Find Best Score for this word
            if match_scores:
                best_score = max(match_scores)
            else:
                best_score = 0.0
            
            group_scores.append(best_score)
            
            # Add metadata for the table
            row_data["✅ Best Match"] = best_score
            matrix_rows.append(row_data)
        
        if not group_scores:
            return 0.0, None
        
        final_score = sum(group_scores) / len(group_scores)
        
        debug_data = None
        if debug:
            import pandas as pd
            # Create DataFrame
            df = pd.DataFrame(matrix_rows, index=longest_list)
            # Reorder columns to ensure "Best Match" is last
            cols = list(shortest_list) + ["✅ Best Match"]
            df = df[cols]
            debug_data = df

        return final_score, debug_data

# --- Streamlit App ---

st.set_page_config(page_title="String Matching Tester", page_icon="🔍", layout="wide")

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
    custom_score, debug_df = StringMatcher.get_custom_score(name1, name2, debug=True)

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

    # Verification Result (Based on Custom Algo)
    is_verified = custom_score >= threshold
    if is_verified:
        st.success(f"### ✅ Verification Result: VERIFIED (Score: {custom_score*100:.2f}%)")
    else:
        st.error(f"### ❌ Verification Result: NOT MATCHED (Score: {custom_score*100:.2f}%)")
    
    # --- Detailed Explanations ---
    st.subheader("📝 Algorithm Details")
    
    tab1, tab2, tab3, tab4 = st.tabs(["Custom Algorithm", "Levenshtein", "Jaro-Winkler", "Cosine"])
    
    with tab1:
        st.markdown("### 📊 Custom Algorithm: Prefix-Based Word Alignment")
        st.markdown("""
        **How it works:**
        1. Breaks names into words.
        2. Compares every word from Name A against Name B.
        3. Match Logic: Validates if the **start (prefix)** of the word matches.
        4. Strictness: 'Typo' in the middle/end reduces score heavily.
        """)
        
        if debug_df is not None:
            st.dataframe(
                debug_df.style.format("{:.2%}"), 
                use_container_width=True
            )
            st.markdown(f"**Final Calculation:** `Average(Best Matches)` = **{custom_score*100:.2f}%**")
        else:
            st.write("No debug data available.")

    with tab2:
        st.markdown("### Levenshtein Distance")
        st.markdown(f"""
        **Score:** `{lev_score*100:.2f}%`
        
        **Explanation:** It counts the number of edits (insertions, deletions, substitutions) needed to change one name into the other.
        - **Good for:** General typos anywhere in the string.
        - **Bad for:** Word swaps (e.g. "Ramesh Kumar" vs "Kumar Ramesh" scores very low).
        """)

    with tab3:
        st.markdown("### Jaro-Winkler Similarity")
        st.markdown(f"""
        **Score:** `{jaro_score*100:.2f}%`
        
        **Explanation:** Similar to Levenshtein but gives a **bonus** if the beginning of the strings match.
        - **Good for:** Names where the first name is likely correct but surname might have a typo.
        - **Bad for:** Completely different words.
        """)
        
    with tab4:
        st.markdown("### Cosine Similarity (Word-Based)")
        st.markdown(f"""
        **Score:** `{cosine_score*100:.2f}%`
        
        **Explanation:** Treats names as a "Bag of Words". Order doesn't matter.
        - **Good for:** Word swaps ("Ramesh Kumar" vs "Kumar Ramesh" get 100%).
        - **Bad for:** Typos. Even a single letter difference ("Ramesh" vs "Rames") means the words are considered completely different (0% match).
        """)
