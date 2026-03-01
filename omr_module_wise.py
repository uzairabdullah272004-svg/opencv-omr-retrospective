# modular_omr_grader.py
import cv2
import numpy as np
import pandas as pd
import sys
import os
from collections import defaultdict

# --- Configuration Constants ---
DEFAULT_IMAGE = 'student_sheet_filled.png'
RESULTS_CSV = 'student_answers.csv'
MASTER_CSV = 'master_answers.csv'
OUTPUT_IMAGE = 'omr_graded_output.png'

# Bubble detection parameters
BUBBLE_MIN_AREA = 150
BUBBLE_MAX_AREA = 2500
BUBBLE_MIN_CIRCULARITY = 0.7
BUBBLE_ASPECT_RATIO_RANGE = (0.7, 1.3)

# Visualization parameters
COLORS = {
    'row': (255, 0, 0),
    'correct': (0, 255, 0),
    'wrong': (0, 0, 255),
    'bubble': (255, 0, 0),
    'text': (0, 0, 0)
}
ALPHA = 0.15
THICKNESS = {
    'row': 2,
    'bubble': 2,
    'highlight': 4
}


def parse_arguments():
    """Parse command line arguments and return image path."""
    if len(sys.argv) < 2:
        image_path = DEFAULT_IMAGE
        print(f"Usage: python {sys.argv[0]} <path_to_image>\nUsing default '{image_path}'")
    else:
        image_path = sys.argv[1]
    return image_path


def load_and_preprocess_image(image_path):
    """
    Load image and convert to grayscale and binary format.
    
    Returns:
        tuple: (original_image, gray_image, binary_image)
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    print(f"Loaded image: {image_path} shape={image.shape}")
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    print(f"Converted to grayscale. Shape: {gray.shape}")
    
    # Binarize using Otsu's threshold
    _, binarized = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    print("Binarized image using Otsu's threshold.")
    
    return image, gray, binarized


def is_bubble(contour):
    """Determine if a contour represents a valid bubble based on geometric properties."""
    area = cv2.contourArea(contour)
    if not (BUBBLE_MIN_AREA < area < BUBBLE_MAX_AREA):
        return False
    
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return False
    
    circularity = 4 * np.pi * area / (perimeter * perimeter)
    if circularity < BUBBLE_MIN_CIRCULARITY:
        return False
    
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = float(w) / h
    if not (BUBBLE_ASPECT_RATIO_RANGE[0] <= aspect_ratio <= BUBBLE_ASPECT_RATIO_RANGE[1]):
        return False
    
    return True


def is_in_corner(cx, cy, img_shape, margin=100):
    """Check if a point is located in one of the four corners of the image."""
    h, w = img_shape[:2]
    return (
        (cx < margin and cy < margin) or
        (cx > w - margin and cy < margin) or
        (cx < margin and cy > h - margin) or
        (cx > w - margin and cy > h - margin)
    )


def detect_bubbles(binarized_image, original_image):
    """
    Detect bubble contours in the binarized image.
    
    Returns:
        list: List of bubble dictionaries with cx, cy, and contour information
    """
    # Apply morphological operations
    kernel = np.ones((3, 3), np.uint8)
    processed = cv2.morphologyEx(binarized_image, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, hierarchy = cv2.findContours(processed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    print(f"Total contours found: {len(contours)}")
    
    bubbles = []
    if hierarchy is not None:
        for i, contour in enumerate(contours):
            # Only process outer contours (no parent)
            if hierarchy[0][i][3] == -1:
                if is_bubble(contour):
                    # Calculate centroid
                    M = cv2.moments(contour)
                    if M['m00'] != 0:
                        cx = int(M['m10'] / M['m00'])
                        cy = int(M['m01'] / M['m00'])
                        
                        # Skip bubbles in corners
                        if is_in_corner(cx, cy, original_image.shape, margin=100):
                            continue
                        
                        bubbles.append({'cx': cx, 'cy': cy, 'contour': contour})
    
    print(f"Potential bubbles detected: {len(bubbles)}")
    return bubbles


def organize_bubbles_by_rows(bubbles):
    """
    Organize bubbles into 16 rows based on y-coordinates.
    
    Returns:
        list: Bubbles with row information added
    """
    if not bubbles:
        return bubbles
    
    # Group bubbles into 16 rows by y-coordinate
    ys = np.array([b['cy'] for b in bubbles])
    row_edges = np.percentile(ys, np.linspace(0, 100, 17))
    
    for bubble in bubbles:
        for r in range(16):
            if row_edges[r] <= bubble['cy'] <= row_edges[r+1]:
                bubble['row'] = r
                break
    
    return bubbles


def assign_questions_and_choices(bubbles):
    """
    Assign question numbers and choice indices to bubbles based on their position.
    
    Returns:
        list: Bubbles with question and choice information added
    """
    question_bubbles = []
    
    for r in range(16):
        row_bubbles = [b for b in bubbles if b.get('row') == r]
        if len(row_bubbles) != 15:
            print(f"Row {r+1}: {len(row_bubbles)} bubbles detected (expected 15)")
            continue
        
        # Sort bubbles by x-coordinate
        row_bubbles_sorted = sorted(row_bubbles, key=lambda b: b['cx'])
        
        # Assign question numbers and choices
        for i, bubble in enumerate(row_bubbles_sorted):
            question_num = r + 1 + (i // 5) * 16
            bubble['question'] = question_num
            bubble['choice'] = i % 5
            question_bubbles.append(bubble)
    
    return question_bubbles


def extract_student_answers(question_bubbles, binarized_image):
    """
    Extract student answers by analyzing bubble fill intensity.
    
    Returns:
        list: List of answer dictionaries with question and answer
    """
    # Group bubbles by question
    question_to_bubbles = defaultdict(list)
    for bubble in question_bubbles:
        question_to_bubbles[bubble['question']].append(bubble)
    
    answers = []
    for q in range(1, 49):
        bubbles = question_to_bubbles.get(q, [])
        if len(bubbles) != 5:
            print(f"Question {q}: {len(bubbles)} bubbles found (expected 5)")
            answers.append({'question': q, 'answer': ''})
            continue
        
        # Calculate fill scores for each bubble
        fill_scores = []
        for bubble in bubbles:
            mask = np.zeros(binarized_image.shape, dtype=np.uint8)
            cv2.drawContours(mask, [bubble['contour']], -1, 255, -1)
            mean_val = cv2.mean(binarized_image, mask=mask)[0]
            fill_scores.append(mean_val)
        
        # Determine the most filled bubble
        filled_idx = np.argmax(fill_scores)
        sorted_scores = sorted(fill_scores, reverse=True)
        
        # Check if there's a clear winner (significant difference)
        if sorted_scores[0] - sorted_scores[1] < 20:
            answer = ''  # Ambiguous or no clear answer
        else:
            answer = chr(ord('A') + filled_idx)
        
        answers.append({'question': q, 'answer': answer})
    
    return answers


def save_student_answers(answers):
    """Save student answers to CSV file."""
    answers_df = pd.DataFrame(answers)
    answers_df.to_csv(RESULTS_CSV, index=False)
    print(f"Saved student answers to {RESULTS_CSV}")
    return answers_df


def load_master_answers():
    """Load master answers from CSV file."""
    try:
        master_df = pd.read_csv(MASTER_CSV)
        return master_df
    except FileNotFoundError:
        print(f"Master answers file not found: {MASTER_CSV}")
        return None


def compare_and_grade_answers(student_answers_df, master_df):
    """
    Compare student answers with master answers and calculate grades.
    
    Returns:
        tuple: (results_df, score_info)
    """
    if master_df is None:
        return None, None
    
    # Sort both dataframes
    student_answers_df = student_answers_df.sort_values('question').reset_index(drop=True)
    master_df = master_df.sort_values('Question').reset_index(drop=True)
    
    results = []
    total = len(master_df)
    obtained = 0
    
    for i in range(total):
        qnum = master_df.loc[i, 'Question']
        correct = master_df.loc[i, 'Answer']
        student = student_answers_df.loc[i, 'answer'] if i < len(student_answers_df) else ''
        mark = int(str(student).strip().upper() == str(correct).strip().upper())
        obtained += mark
        
        results.append({
            'question number': qnum,
            'correct answer': correct,
            'student answer': student,
            'marks': mark
        })
    
    # Add summary rows
    percent = 100.0 * obtained / total if total else 0.0
    results.append({
        'question number': 'Total',
        'correct answer': total,
        'student answer': 'Obtained',
        'marks': obtained
    })
    results.append({
        'question number': 'Percentage',
        'correct answer': '',
        'student answer': '',
        'marks': f'{percent:.2f}%'
    })
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_CSV, index=False)
    
    score_info = {'obtained': obtained, 'total': total, 'percentage': percent}
    print(f"Results written to {RESULTS_CSV}. Score: {obtained}/{total} ({percent:.2f}%)")
    
    return results_df, score_info


def visualize_results(original_image, question_bubbles, student_answers_df, master_df):
    """
    Create visualization of the graded OMR sheet.
    
    Returns:
        numpy.ndarray: Visualization image
    """
    vis = original_image.copy()
    
    if master_df is None:
        print("Cannot create visualization without master answers")
        return vis
    
    # Create answer dictionaries for quick lookup
    master_answers = {int(row['Question']): row['Answer'] for _, row in master_df.iterrows()}
    student_answers = {int(row['question']): row['answer'] for _, row in student_answers_df.iterrows()}
    
    # Group bubbles by question
    question_to_bubbles = defaultdict(list)
    for bubble in question_bubbles:
        question_to_bubbles[bubble['question']].append(bubble)
    
    # Draw row backgrounds
    for r in range(16):
        row_bubbles = [b for b in question_bubbles if b.get('row') == r]
        if not row_bubbles:
            continue
        
        # Calculate row bounds
        min_y = min(b['cy'] for b in row_bubbles)
        max_y = max(b['cy'] for b in row_bubbles)
        min_x = min(b['cx'] for b in row_bubbles)
        max_x = max(b['cx'] for b in row_bubbles)
        
        # Draw semi-transparent row background
        overlay = vis.copy()
        cv2.rectangle(overlay, (min_x-25, min_y-25), (max_x+25, max_y+25), COLORS['row'], -1)
        cv2.addWeighted(overlay, ALPHA, vis, 1 - ALPHA, 0, vis)
        
        # Draw bubble contours
        for bubble in row_bubbles:
            cv2.drawContours(vis, [bubble['contour']], -1, COLORS['bubble'], THICKNESS['bubble'])
    
    # Highlight student answers
    for q in range(1, 49):
        bubbles = question_to_bubbles.get(q, [])
        if len(bubbles) != 5:
            continue
        
        student_ans = student_answers.get(q, '')
        correct_ans = master_answers.get(q, '')
        
        for idx, bubble in enumerate(bubbles):
            choice_letter = chr(ord('A') + idx)
            
            # Highlight student's answer
            if student_ans == choice_letter:
                color = COLORS['correct'] if student_ans == correct_ans else COLORS['wrong']
                cv2.drawContours(vis, [bubble['contour']], -1, color, THICKNESS['highlight'])
            
            # Add question number label
            if idx == 0:
                q_text = str(q)
                (text_width, _), _ = cv2.getTextSize(q_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.putText(vis, q_text, (bubble['cx'] - text_width // 2, bubble['cy'] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['text'], 2)
    
    return vis


def save_and_display_results(vis_image, binarized_image):
    """Save visualization and display results."""
    # Save graded image
    cv2.imwrite(OUTPUT_IMAGE, vis_image)
    print(f"Saved graded image to {OUTPUT_IMAGE}")
    
    # Display images
    cv2.imshow("Graded Sheet", vis_image)
    cv2.imshow("Binarized", binarized_image)
    print("Press any key in the image window to exit...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def load_and_display_results():
    """Load and display results CSV if it exists."""
    if os.path.exists(RESULTS_CSV):
        df = pd.read_csv(RESULTS_CSV)
        print(f"Loaded results CSV: {RESULTS_CSV}")
        print(df.head())
    else:
        print(f"Results CSV not found: {RESULTS_CSV}")


def main():
    """Main function that orchestrates the entire OMR sheet processing workflow."""
    try:
        # 1. Parse arguments
        image_path = parse_arguments()
        
        # 2. Load and preprocess image
        original_image, gray_image, binarized_image = load_and_preprocess_image(image_path)
        
        # 3. Detect bubbles
        bubbles = detect_bubbles(binarized_image, original_image)
        
        # 4. Organize bubbles by rows
        bubbles_with_rows = organize_bubbles_by_rows(bubbles)
        
        # 5. Assign questions and choices
        question_bubbles = assign_questions_and_choices(bubbles_with_rows)
        
        # 6. Extract student answers
        student_answers = extract_student_answers(question_bubbles, binarized_image)
        
        # 7. Save student answers
        student_answers_df = save_student_answers(student_answers)
        
        # 8. Load master answers and compare
        master_df = load_master_answers()
        results_df, score_info = compare_and_grade_answers(student_answers_df, master_df)
        
        # 9. Create visualization
        vis_image = visualize_results(original_image, question_bubbles, student_answers_df, master_df)
        
        # 10. Save and display results
        save_and_display_results(vis_image, binarized_image)
        
        # 11. Load and display final results
        load_and_display_results()
        
    except Exception as e:
        print(f"Error during processing: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)