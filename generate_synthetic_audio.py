"""
Generate ~1000 synthetic audio samples for emotion recognition training
Uses gTTS (Google Text-to-Speech) to generate diverse emotional speech
"""

import os
import shutil
from pathlib import Path
from gtts import gTTS
import random

# Emotion-specific phrases
EMOTION_PHRASES = {
    "happy": [
        "I am so happy and excited today!",
        "This is the best day of my life!",
        "I love everything about this moment!",
        "What a wonderful and fantastic day!",
        "I am thrilled and delighted!",
        "Life is amazing and beautiful!",
        "I feel incredible and joyful!",
        "Everything is perfect and wonderful!",
        "I am so glad and pleased!",
        "What an amazing and fantastic experience!",
        "I am cheerful and lighthearted!",
        "This makes me so happy!",
        "I feel like celebrating!",
        "What great news and wonderful timing!",
        "I am feeling so optimistic and positive!",
        "This brings such joy to my heart!",
        "I feel blessed and fortunate!",
        "What a delightful and lovely moment!",
        "I am bursting with happiness!",
        "Everything feels right and wonderful!",
    ],
    "sad": [
        "I feel so sad and unhappy right now.",
        "This is the worst day ever.",
        "I am feeling really down and depressed.",
        "Everything is going wrong for me.",
        "I feel lonely and miserable.",
        "My heart is broken and hurting.",
        "I cannot handle this sadness anymore.",
        "Life feels so empty and meaningless.",
        "I am grieving and devastated.",
        "Nothing seems to matter anymore.",
        "I feel lost and hopeless.",
        "This pain is unbearable.",
        "I am drowning in sorrow.",
        "Everything I do turns out wrong.",
        "I feel like giving up.",
        "My dreams have been shattered.",
        "I am exhausted and worn out.",
        "This loneliness is crushing me.",
        "I feel abandoned and forgotten.",
        "My spirit is completely broken.",
    ],
    "angry": [
        "I am so angry and furious right now!",
        "This is absolutely unacceptable!",
        "How dare you do this to me!",
        "I am boiling with rage!",
        "This makes me incredibly mad!",
        "I cannot believe this happened!",
        "I am seething with anger!",
        "This is infuriating and outrageous!",
        "I am fed up and tired of this!",
        "Get out of my sight immediately!",
        "I am livid with anger!",
        "This is completely ridiculous!",
        "How could you betray me like this!",
        "I am absolutely furious!",
        "This is unbearable and intolerable!",
        "I am ready to explode!",
        "This makes my blood boil!",
        "I am filled with rage and hatred!",
        "This is the last straw!",
        "I am at my breaking point!",
    ],
    "neutral": [
        "The weather today is cloudy.",
        "I am going to the store.",
        "The meeting is at three o'clock.",
        "This is a normal day.",
        "I need to complete this task.",
        "The report is due tomorrow.",
        "I will attend the event.",
        "This is standard procedure.",
        "The data shows average results.",
        "Everything is as expected.",
        "I am proceeding with my plans.",
        "The situation is stable and calm.",
        "Nothing unusual has occurred.",
        "I am continuing with my routine.",
        "This is typical and ordinary.",
        "The information is correct.",
        "I acknowledge this matter.",
        "The timeline remains unchanged.",
        "This is acceptable and fine.",
        "I am maintaining my schedule.",
    ],
    "fearful": [
        "I am terrified and scared!",
        "Something is wrong, I can feel it!",
        "Please help me, I am frightened!",
        "What if something bad happens?",
        "I cannot do this, I am too afraid!",
        "This is terrifying and horrifying!",
        "I feel threatened and unsafe!",
        "I cannot stop trembling with fear!",
        "What was that sound?",
        "I am paralyzed with terror!",
        "Please do not leave me alone!",
        "I am shaking with dread!",
        "This is absolutely petrifying!",
        "I feel anxious and worried!",
        "Something bad is going to happen!",
        "I cannot breathe, I am so scared!",
        "Please protect me from harm!",
        "I am filled with panic and dread!",
        "This uncertainty is terrifying!",
        "I am afraid of what comes next!",
    ],
    "disgusted": [
        "This is absolutely revolting!",
        "I find this completely repulsive!",
        "This is disgusting and vile!",
        "I cannot stand this anymore!",
        "This makes me feel sick!",
        "How repugnant and loathsome!",
        "This is utterly abominable!",
        "I am deeply disgusted by this!",
        "This is nauseating and offensive!",
        "I find this extremely distasteful!",
        "This turns my stomach!",
        "What a detestable thing to do!",
        "I am revolted and appalled!",
        "This is morally repugnant!",
        "I cannot tolerate this behavior!",
        "This is contemptible and shameful!",
        "I find this behavior despicable!",
        "This conduct is abhorrent!",
        "I am filled with disgust!",
        "This is reprehensible and wrong!",
    ],
    "surprised": [
        "Oh my goodness, I cannot believe this!",
        "What? This is so unexpected!",
        "Wow, I was not expecting this!",
        "This came as a complete shock!",
        "I am astonished and amazed!",
        "What a surprising turn of events!",
        "I am taken aback by this!",
        "This is incredible and astounding!",
        "I did not see this coming!",
        "This is remarkably surprising!",
        "What an unexpected twist!",
        "I am stunned and bewildered!",
        "How surprising and shocking!",
        "This is beyond what I expected!",
        "I am caught off guard!",
        "What a startling revelation!",
        "This is mind-blowing!",
        "I cannot believe my ears!",
        "This is wonderfully surprising!",
        "What an extraordinary development!",
    ],
}

def generate_audio_file(text, emotion, file_number, output_dir, lang="en"):
    """Generate an audio file from text using gTTS"""
    try:
        os.makedirs(output_dir, exist_ok=True)
        
        # Create filename
        filename = f"{emotion}_{file_number:04d}.mp3"
        filepath = os.path.join(output_dir, filename)
        
        # Generate speech
        tts = gTTS(text=text, lang=lang, slow=False)
        tts.save(filepath)
        
        return True
    except Exception as e:
        print(f"  ❌ Failed to generate {emotion}_{file_number}: {e}")
        return False

def main():
    print("=" * 70)
    print("AUDIO DATASET GENERATOR (Synthetic via gTTS)")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data", "audio")
    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")
    
    # Clean up old data
    for d in [train_dir, test_dir]:
        if os.path.exists(d):
            print(f"\n🗑️  Cleaning {d}...")
            shutil.rmtree(d)
    
    # Create emotion folders
    emotions = list(EMOTION_PHRASES.keys())
    print(f"\n📂 Emotions to generate: {', '.join(emotions)}")
    
    # Generate ~140 samples per emotion (~1000 total)
    samples_per_emotion = 140
    total_generated = 0
    
    print(f"\n🎤 Generating ~{samples_per_emotion * len(emotions)} audio files...")
    print("-" * 70)
    
    for emotion in emotions:
        print(f"\n{emotion.upper()}:")
        phrases = EMOTION_PHRASES[emotion]
        generated = 0
        
        for i in range(samples_per_emotion):
            # Get a phrase (cycle through or random)
            phrase = phrases[i % len(phrases)]
            
            # Randomly vary the phrase slightly (add modifiers)
            variations = [
                phrase,
                phrase + " Really!",
                phrase + " You know?",
                phrase + " I swear!",
                phrase + " Honestly!",
                phrase.upper() if random.random() > 0.7 else phrase,
            ]
            selected_phrase = random.choice(variations)
            
            # Generate to train folder
            if generate_audio_file(selected_phrase, emotion, i, os.path.join(train_dir, emotion)):
                generated += 1
        
        total_generated += generated
        print(f"  ✅ Generated {generated}/{samples_per_emotion} files")
    
    print(f"\n✅ Total files generated: {total_generated}")
    
    # Create test split (move 20% of each emotion to test)
    print("\n✂️  Creating test split (20% of data)...")
    print("-" * 70)
    
    test_count = 0
    for emotion in emotions:
        emotion_train_dir = os.path.join(train_dir, emotion)
        emotion_test_dir = os.path.join(test_dir, emotion)
        
        if os.path.exists(emotion_train_dir):
            os.makedirs(emotion_test_dir, exist_ok=True)
            
            # Get all files
            files = sorted(os.listdir(emotion_train_dir))
            # Take 20% for test
            test_files = files[:len(files)//5]
            
            for file in test_files:
                src = os.path.join(emotion_train_dir, file)
                dst = os.path.join(emotion_test_dir, file)
                shutil.move(src, dst)
                test_count += 1
            
            print(f"  {emotion:12s}: {len(test_files):3d} -> test")
    
    # Print final statistics
    print("\n📊 Final Dataset Statistics:")
    print("-" * 70)
    
    train_total = 0
    for emotion in emotions:
        emotion_dir = os.path.join(train_dir, emotion)
        if os.path.exists(emotion_dir):
            count = len(os.listdir(emotion_dir))
            train_total += count
            print(f"  Train - {emotion:12s}: {count:4d} files")
    
    print()
    test_total = 0
    for emotion in emotions:
        emotion_dir = os.path.join(test_dir, emotion)
        if os.path.exists(emotion_dir):
            count = len(os.listdir(emotion_dir))
            test_total += count
            print(f"  Test  - {emotion:12s}: {count:4d} files")
    
    print("-" * 70)
    print(f"  Total Train: {train_total} files")
    print(f"  Total Test:  {test_total} files")
    print(f"  TOTAL:       {train_total + test_total} files")
    
    print("\n✅ Dataset generation complete!")
    print(f"\nNext step: Run training with")
    print("  python train_audio_model.py")

if __name__ == "__main__":
    main()
