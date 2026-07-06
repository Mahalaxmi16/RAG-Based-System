import os 
import subprocess
import winreg

# Refresh PATH from registry to detect ffmpeg if recently installed
def refresh_path():
    paths = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment") as key:
            paths.append(winreg.QueryValueEx(key, "Path")[0])
    except Exception:
        pass
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
            paths.append(winreg.QueryValueEx(key, "Path")[0])
    except Exception:
        pass
    if paths:
        os.environ["PATH"] = os.path.expandvars(";".join(paths))

refresh_path()

# Ensure the audios directory exists
os.makedirs("audios", exist_ok=True)

files = os.listdir("videos") 
for file in files: 
    # Check if the file matches the "Lec-XX_ Name" pattern
    if file.startswith("Lec-") and "_" in file:
        parts = file.split("_ ", 1)
        tutorial_number = parts[0].split("-")[1]
        remaining = parts[1]
        file_name, _ = os.path.splitext(remaining)
    else:
        # Fallback for unexpected naming patterns
        file_name, _ = os.path.splitext(file)
        tutorial_number = "unknown"
        
    print(f"Processing Lecture {tutorial_number}: {file_name}")
    
    # Input and output paths
    input_path = os.path.join("videos", file)
    output_path = os.path.join("audios", f"{tutorial_number}_{file_name}.mp3")
    
    # Run ffmpeg to convert video to mp3
    subprocess.run(["ffmpeg", "-y", "-i", input_path, output_path])