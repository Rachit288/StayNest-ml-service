import pandas as pd
import os

# CONFIGURATION
INPUT_FILE = "./data/listings.csv"
OUTPUT_FILE = "./data/cleaned_listings.csv"

def clean_data():
    print(f"Loading data from {INPUT_FILE}...")
    
    # 1. UPDATED: Added 'number_of_reviews' to the list
    cols_to_keep = [
        'id', 'name', 'description', 'price', 'amenities', 
        'review_scores_rating', 'number_of_reviews',  # <--- NEW
        'neighbourhood_cleansed', 'property_type',
        'latitude', 'longitude', 'accommodates' 
    ]
    
    try:
        df = pd.read_csv(INPUT_FILE, usecols=cols_to_keep)
    except FileNotFoundError:
        print(f"Error: Could not find {INPUT_FILE}.")
        return

    # 2. Clean Price
    if df['price'].dtype == 'object':
        df['price'] = df['price'].replace('[\$,]', '', regex=True).astype(float)
    
    # 3. Handle Missing Values
    df['description'] = df['description'].fillna("No description provided.")
    df['name'] = df['name'].fillna("Untitled Listing")
    df['amenities'] = df['amenities'].fillna("[]")
    
    # Handle Ratings & Reviews
    df['review_scores_rating'] = df['review_scores_rating'].fillna(0)
    df['number_of_reviews'] = df['number_of_reviews'].fillna(0).astype(int) # <--- NEW
    
    df['accommodates'] = df['accommodates'].fillna(2).astype(int) 

    # 4. Generate AI Text Blob (Updated with Reviews & Rating)
    # Adding reviews to the text helps the AI find "highly rated" places
    df['text_for_ai'] = (
        "Title: " + df['name'] + "\n" +
        "Type: " + df['property_type'] + "\n" +
        "Location: " + df['neighbourhood_cleansed'] + "\n" +
        "Price: $" + df['price'].astype(str) + "\n" +
        "Guests: " + df['accommodates'].astype(str) + "\n" + 
        "Rating: " + df['review_scores_rating'].astype(str) + " stars (" + df['number_of_reviews'].astype(str) + " reviews)\n" + # <--- NEW
        "Amenities: " + df['amenities'] + "\n" +
        "Description: " + df['description']
    )

    print(f"Saving {len(df)} rows to {OUTPUT_FILE}...")
    df.to_csv(OUTPUT_FILE, index=False)
    print("Done!")

if __name__ == "__main__":
    os.makedirs("./data", exist_ok=True)
    clean_data()