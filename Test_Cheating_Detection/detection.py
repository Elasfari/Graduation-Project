import os

def process_candidate_exam(candidate_name, frames_folder):
    # Imported here so the pure analysis below can be tested without loading YOLO.
    from Test_Cheating_Detection.frame_analysis import process_directory

    result = process_directory(frames_folder)
    
    # Analyze the results
    analysis = analyze_results(result)
    
    # Extract just the filenames for phone usage frames
    phone_frames = [os.path.basename(frame) for frame in analysis["phone_usage_frames"]]
    
    # Extract just the filenames for frames with multiple people
    multiple_people_frames = [os.path.basename(frame) for frame in analysis["multiple_people_frames"]]
    
    # Format the output in the exact format requested
    formatted_result = {
        "Candidate": candidate_name,
        "Phone usage detected": len(phone_frames),
        "Frames with phone detection": phone_frames if phone_frames else [],
        "People detected (more than 1)": len(multiple_people_frames),
        "Frames with multiple people detection": multiple_people_frames if multiple_people_frames else [],
        "People count changes detected": len(analysis["people_count_changes"]),
        "Total frames processed": len(result)
    }
    
    return formatted_result

# Process results to detect phone usage and people count changes
def analyze_results(results):
    phone_usage_frames = []
    multiple_people_frames = []  # Changed to track frames with multiple people
    people_count_changes = []
    previous_count = None
    unique_people_counts = set()
    
    for i, frame in enumerate(results):
        # Check for phone usage
        if frame['communication_device_present']:
            phone_usage_frames.append(frame['image_path'])
        
        # Track frames with multiple people detected (more than 1)
        if frame['people_count'] > 1:
            multiple_people_frames.append(frame['image_path'])
        
        # Track unique people counts
        unique_people_counts.add(frame['people_count'])
        
        # Check for people count changes
        current_count = frame['people_count']
        if previous_count is not None and current_count != previous_count:
            people_count_changes.append({
                'frame': frame['image_path'],
                'previous_count': previous_count,
                'current_count': current_count
            })
        previous_count = current_count
    
    return {
        "phone_usage_frames": phone_usage_frames,
        "multiple_people_frames": multiple_people_frames,  # Updated name
        "people_count_changes": people_count_changes,
        "unique_people_counts": sorted(list(unique_people_counts))
    }
