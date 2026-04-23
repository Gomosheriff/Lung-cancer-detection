import numpy as np
import os
import tensorflow as tf
from keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
from PIL import Image
import streamlit as st
import cv2
import feedparser

from PIL import Image, ImageOps
import numpy as np

def main():
    # Add the image for banner of App
    image = "logo.png"
    st.image(image, use_column_width=True)



    menu = ["Home page", "Upload a scan", "About"]
    selected_menu = st.selectbox("Main Menu", menu)

    


    if selected_menu == "Home page":
        
            image = "home.png"
            st.image(image, use_column_width=True)
        


    elif selected_menu == "Upload a scan":
        @st.cache_data
        def loading_model():
            fp = "my_model2.h5"
            model_loader = load_model(fp)
            return model_loader

        cnn = loading_model()
        st.title('Lung Cancer Detection using CT-Scan Images')
        uploaded_file = st.file_uploader("Upload a CT-SCAN Image",type=['png','jpeg','jpg'])
        if uploaded_file is not None:
            file_details = {"FileName":uploaded_file.name,"FileType":uploaded_file.type,"FileSize":uploaded_file.size}
            st.write(file_details)
        # display image
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, use_column_width=True)

            # read image and resize
            ved_img = load_img(uploaded_file, target_size=(224, 224))
        if uploaded_file is not None:
            # Preprocessing the image
            pp_ved_img = img_to_array(ved_img)
            pp_ved_img = pp_ved_img/255
            pp_ved_img = np.expand_dims(pp_ved_img, axis=0)

            #predict
            hardik_preds= cnn.predict(pp_ved_img)
            print(hardik_preds[0])

            if hardik_preds[0][0]>= 0.5:
                out = ('{:.2%} percent confirmed that this is not cancerous'.format(hardik_preds[0][0]))
                st.balloons()
                st.success(out)

            else: 
                out = ('{:.2%} percent confirmed that this is a Lung Cancer Case'.format(1-hardik_preds[0][0]))
                st.error(out)


    elif selected_menu == "About":
        st.write("Imagine a future where early lung cancer detection is accessible and affordable for everyone. That's the vision behind our AI-powered CT scan analysis system. We empower individuals to take control of their health by offering precise cancer risk assessments based on cutting-edge technology. our mission is to Revolutionize lung cancer screening: We leverage the power of artificial intelligence and machine learning to analyze CT scans with superior accuracy, enabling earlier diagnosis and better treatment outcomes.Break down barriers to healthcare: We believe everyone deserves access to life-saving technology, regardless of financial limitations. Therefore, we strive to make our solution affordable and accessible for individuals and healthcare providers alike.Empower informed decision-making: Equipped with a personalized risk assessment, individuals can make informed decisions about their health alongside their healthcare team, promoting preventative measures and timely interventions.Join us today and let's fight lung cancer together.")
        st.header("Contact Us")
        st.write("Email: tasegomo@Gmail.Com") 

        def send_satisfaction_rate(rate):
            with open("customer_ratings.txt", "a", encoding="utf-8") as file:
                file.write(str(rate) + "\n")
                    
        # Function to calculate average satisfaction rate
        def calculate_average_satisfaction_rate():
            with open("customer_ratings.txt", "r", encoding="utf-8") as file:
                rates = [int(line.strip().replace("★", "").replace("☆", "")) for line in file.readlines() if line.strip() and line.strip().replace("★", "").replace("☆", "").isdigit()]
                return sum(rates) / len(rates) if rates else 0

        st.markdown("## Rate The software")
        st.write("Please take a moment to rate your experience with the SOLiGence app:")

        star_rating = st.radio("", ["★", "★★", "★★★", "★★★★", "★★★★★"])
        submit_button = st.empty()
        clicked = submit_button.button("Submit rating")

        if clicked:
            submit_button.empty()
            send_satisfaction_rate(star_rating)
            average_rate = calculate_average_satisfaction_rate()
            st.write("Thank you for your feedback!")
            st.write("Average rating:", average_rate)

    
        






    





# Call the main function
if __name__ == '__main__':
    main()