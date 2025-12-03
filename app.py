import streamlit as st
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from PIL import Image
import tempfile
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

st.set_page_config(
    page_title="AI Nutrition Analyzer",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

NUTRITION_DATA = {
    'apple': {'calories': 52, 'protein': 0.3, 'carbs': 14, 'fat': 0.2, 'fiber': 2.4, 'category': 'Fruit'},
    'avocado': {'calories': 160, 'protein': 2, 'carbs': 9, 'fat': 15, 'fiber': 7, 'category': 'Fruit'},
    'banana': {'calories': 89, 'protein': 1.1, 'carbs': 23, 'fat': 0.3, 'fiber': 2.6, 'category': 'Fruit'},
    'cherry': {'calories': 50, 'protein': 1, 'carbs': 12, 'fat': 0.3, 'fiber': 1.6, 'category': 'Fruit'},
    'dragon fruit': {'calories': 60, 'protein': 1.2, 'carbs': 13, 'fat': 0.4, 'fiber': 3, 'category': 'Fruit'},
    'guava': {'calories': 68, 'protein': 2.6, 'carbs': 14, 'fat': 1, 'fiber': 5.4, 'category': 'Fruit'},
    'mango': {'calories': 60, 'protein': 0.8, 'carbs': 15, 'fat': 0.4, 'fiber': 1.6, 'category': 'Fruit'},
    'orange': {'calories': 47, 'protein': 0.9, 'carbs': 12, 'fat': 0.1, 'fiber': 2.4, 'category': 'Fruit'},
    'oren': {'calories': 47, 'protein': 0.9, 'carbs': 12, 'fat': 0.1, 'fiber': 2.4, 'category': 'Fruit'},
    'peach': {'calories': 39, 'protein': 0.9, 'carbs': 10, 'fat': 0.3, 'fiber': 1.5, 'category': 'Fruit'},
    'pear': {'calories': 57, 'protein': 0.4, 'carbs': 15, 'fat': 0.1, 'fiber': 3.1, 'category': 'Fruit'},
    'pineapple': {'calories': 50, 'protein': 0.5, 'carbs': 13, 'fat': 0.1, 'fiber': 1.4, 'category': 'Fruit'},
    'strawberry': {'calories': 33, 'protein': 0.7, 'carbs': 8, 'fat': 0.3, 'fiber': 2, 'category': 'Fruit'},
    'watermelon': {'calories': 30, 'protein': 0.6, 'carbs': 8, 'fat': 0.2, 'fiber': 0.4, 'category': 'Fruit'},
    'cucumber': {'calories': 15, 'protein': 0.7, 'carbs': 3.6, 'fat': 0.1, 'fiber': 0.5, 'category': 'Vegetable'},
    'bitter melon': {'calories': 17, 'protein': 1, 'carbs': 3.7, 'fat': 0.2, 'fiber': 2.8, 'category': 'Vegetable'},
    'brinjal': {'calories': 25, 'protein': 1, 'carbs': 6, 'fat': 0.2, 'fiber': 3, 'category': 'Vegetable'},
    'cabbage': {'calories': 25, 'protein': 1.3, 'carbs': 6, 'fat': 0.1, 'fiber': 2.5, 'category': 'Vegetable'},
    'calabash': {'calories': 12, 'protein': 0.6, 'carbs': 2.5, 'fat': 0.1, 'fiber': 0.5, 'category': 'Vegetable'},
    'capsicum': {'calories': 20, 'protein': 0.9, 'carbs': 4.6, 'fat': 0.2, 'fiber': 1.7, 'category': 'Vegetable'},
    'cauliflower': {'calories': 25, 'protein': 1.9, 'carbs': 5, 'fat': 0.3, 'fiber': 2, 'category': 'Vegetable'},
    'garlic': {'calories': 149, 'protein': 6.4, 'carbs': 33, 'fat': 0.5, 'fiber': 2.1, 'category': 'Vegetable'},
    'ginger': {'calories': 80, 'protein': 1.8, 'carbs': 18, 'fat': 0.8, 'fiber': 2, 'category': 'Vegetable'},
    'green chili': {'calories': 40, 'protein': 2, 'carbs': 9, 'fat': 0.2, 'fiber': 1.5, 'category': 'Vegetable'},
    'kiwi': {'calories': 61, 'protein': 1.1, 'carbs': 15, 'fat': 0.5, 'fiber': 3, 'category': 'Fruit'},
    'lady finger': {'calories': 33, 'protein': 2, 'carbs': 7, 'fat': 0.1, 'fiber': 3.2, 'category': 'Vegetable'},
    'onion': {'calories': 40, 'protein': 1.1, 'carbs': 9, 'fat': 0.1, 'fiber': 1.7, 'category': 'Vegetable'},
    'potato': {'calories': 77, 'protein': 2, 'carbs': 17, 'fat': 0.1, 'fiber': 2.2, 'category': 'Vegetable'},
    'sponge gourd': {'calories': 12, 'protein': 0.5, 'carbs': 2.6, 'fat': 0.1, 'fiber': 0.6, 'category': 'Vegetable'},
    'tomato': {'calories': 18, 'protein': 0.9, 'carbs': 3.9, 'fat': 0.2, 'fiber': 1.2, 'category': 'Vegetable'},
    'egg': {'calories': 155, 'protein': 13, 'carbs': 1.1, 'fat': 11, 'fiber': 0, 'category': 'Protein'},
    'sugar apple': {'calories': 101, 'protein': 2, 'carbs': 25, 'fat': 0.3, 'fiber': 4.4, 'category': 'Fruit'}
}

CALORIE_DICT = {k: v['calories'] for k, v in NUTRITION_DATA.items()}

@st.cache_resource
def load_model():
    model_path = "models/best.pt"
    
    try:
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.error(f"Please ensure model exists at: {model_path}")
        return None

def detect_and_calculate(image, model):
    img_array = np.array(image)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    detected_items = []
    total_calories = 0
    
    results = model(img_bgr)
    
    for r in results:
        boxes = r.boxes
        for box in boxes:
            c = box.cls
            class_name = model.names[int(c)]
            if class_name.lower() in CALORIE_DICT:
                calories = CALORIE_DICT.get(class_name.lower(), 0)
                confidence = float(box.conf[0])
                
                detected_items.append({
                    'name': class_name.lower(),
                    'calories': calories,
                    'confidence': confidence
                })
                total_calories += calories
                
                x1, y1, x2, y2 = box.xyxy[0]
                cv2.rectangle(img_bgr, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                label = f'{class_name}: {calories} kcal'
                cv2.putText(img_bgr, label, (int(x1), int(y1)-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    result_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return result_img, detected_items, total_calories

def create_calorie_distribution_chart(detected_items):
    df = pd.DataFrame(detected_items)
    fig = px.pie(df, values='calories', names='name', 
                 title='Calorie Distribution',
                 color_discrete_sequence=px.colors.qualitative.Set3)
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=350, showlegend=False, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def create_macro_breakdown_chart(detected_items):
    total_protein = sum(NUTRITION_DATA[item['name']]['protein'] for item in detected_items)
    total_carbs = sum(NUTRITION_DATA[item['name']]['carbs'] for item in detected_items)
    total_fat = sum(NUTRITION_DATA[item['name']]['fat'] for item in detected_items)
    
    fig = go.Figure(data=[
        go.Bar(name='Protein', x=['Macronutrients'], y=[total_protein], marker_color='#FF6B6B'),
        go.Bar(name='Carbs', x=['Macronutrients'], y=[total_carbs], marker_color='#4ECDC4'),
        go.Bar(name='Fat', x=['Macronutrients'], y=[total_fat], marker_color='#FFE66D')
    ])
    fig.update_layout(
        title='Macronutrient Breakdown (g)',
        barmode='group',
        height=350,
        showlegend=True,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="",
        yaxis_title="Grams"
    )
    return fig

def create_item_comparison_chart(detected_items):
    df = pd.DataFrame(detected_items)
    fig = px.bar(df, x='name', y='calories', 
                 title='Calorie Comparison by Item',
                 color='calories',
                 color_continuous_scale='Reds',
                 labels={'name': 'Food Item', 'calories': 'Calories (kcal)'})
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20), showlegend=False)
    fig.update_xaxes(tickangle=-45)
    return fig

def calculate_health_score(detected_items):
    if not detected_items:
        return 0
    
    score = 0
    for item in detected_items:
        category = NUTRITION_DATA[item['name']]['category']
        fiber = NUTRITION_DATA[item['name']]['fiber']
        
        if category in ['Fruit', 'Vegetable']:
            score += 30
        elif category == 'Processed':
            score += 5
        else:
            score += 10
        
        score += min(fiber * 5, 20)
    
    return min(score / len(detected_items), 100)

def main():
    st.title("🥗 AI Nutrition Analyzer")
    st.markdown("### Analyze your meals with AI-powered food detection and nutritional insights")
    
    with st.sidebar:
        st.header("⚙️ Settings")
        st.markdown("---")
        daily_calorie_goal = st.number_input("Daily Calorie Goal (kcal)", 
                                              min_value=1000, max_value=5000, 
                                              value=2000, step=100)
        st.markdown("---")
        st.info("📊 Upload an image to see detailed nutritional analysis")
    
    model = load_model()
    
    if model is None:
        st.error("⚠️ AI model not found. Please ensure the model exists at the expected location")
        return
    
    uploaded_file = st.file_uploader(
        "📸 Upload Food Image",
        type=['png', 'jpg', 'jpeg'],
        help="Upload an image containing food items for analysis"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        with st.spinner("🔍 Analyzing image and detecting food items..."):
            result_img, detected_items, total_calories = detect_and_calculate(image, model)
        
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔬 Detailed Analysis", "📈 Insights", "🎯 Model Training"])
        
        with tab1:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("#### Original Image")
                st.image(image, use_column_width=True)
            
            with col2:
                st.markdown("#### Detection Results")
                st.image(result_img, use_column_width=True)
            
            st.markdown("---")
            
            if detected_items:
                metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
                
                with metric_col1:
                    st.metric("Total Calories", f"{total_calories} kcal", 
                             delta=f"{((total_calories/daily_calorie_goal)*100):.1f}% of daily goal")
                
                with metric_col2:
                    total_protein = sum(NUTRITION_DATA[item['name']]['protein'] for item in detected_items)
                    st.metric("Protein", f"{total_protein:.1f}g")
                
                with metric_col3:
                    total_carbs = sum(NUTRITION_DATA[item['name']]['carbs'] for item in detected_items)
                    st.metric("Carbs", f"{total_carbs:.1f}g")
                
                with metric_col4:
                    total_fat = sum(NUTRITION_DATA[item['name']]['fat'] for item in detected_items)
                    st.metric("Fat", f"{total_fat:.1f}g")
                
                st.markdown("---")
                
                chart_col1, chart_col2 = st.columns(2)
                
                with chart_col1:
                    st.plotly_chart(create_calorie_distribution_chart(detected_items), 
                                   use_container_width=True)
                
                with chart_col2:
                    st.plotly_chart(create_macro_breakdown_chart(detected_items), 
                                   use_container_width=True)
            else:
                st.warning("No food items detected in the image. Please try another image.")
        
        with tab2:
            if detected_items:
                st.markdown("### 🍽️ Detected Items")
                
                for idx, item in enumerate(detected_items, 1):
                    with st.expander(f"**{idx}. {item['name'].title()}** - {item['calories']} kcal", expanded=True):
                        col1, col2, col3 = st.columns([2, 2, 1])
                        
                        with col1:
                            nutrition = NUTRITION_DATA[item['name']]
                            st.markdown(f"""
                            **Nutritional Information (per 100g)**
                            - 🔥 Calories: {nutrition['calories']} kcal
                            - 🥩 Protein: {nutrition['protein']}g
                            - 🍞 Carbs: {nutrition['carbs']}g
                            - 🧈 Fat: {nutrition['fat']}g
                            - 🌾 Fiber: {nutrition['fiber']}g
                            """)
                        
                        with col2:
                            confidence_pct = item['confidence'] * 100
                            st.markdown(f"**Detection Confidence**")
                            st.progress(item['confidence'])
                            st.caption(f"{confidence_pct:.1f}% confident")
                            
                            category = nutrition['category']
                            category_emoji = {"Fruit": "🍎", "Vegetable": "🥬", "Processed": "🍽️", "Beverage": "🥤"}
                            st.markdown(f"**Category:** {category_emoji.get(category, '🍽️')} {category}")
                        
                        with col3:
                            macro_data = {
                                'Nutrient': ['Protein', 'Carbs', 'Fat'],
                                'Amount': [nutrition['protein'], nutrition['carbs'], nutrition['fat']]
                            }
                            mini_fig = px.pie(macro_data, values='Amount', names='Nutrient',
                                             color_discrete_sequence=['#FF6B6B', '#4ECDC4', '#FFE66D'])
                            mini_fig.update_traces(textposition='inside', textinfo='percent')
                            mini_fig.update_layout(height=200, showlegend=False, margin=dict(l=0, r=0, t=0, b=0))
                            st.plotly_chart(mini_fig, use_container_width=True)
                
                st.markdown("---")
                st.plotly_chart(create_item_comparison_chart(detected_items), use_container_width=True)
            else:
                st.info("No items detected. Upload an image to see detailed analysis.")
        
        with tab3:
            if detected_items:
                st.markdown("### 📈 Health & Nutrition Insights")
                
                health_score = calculate_health_score(detected_items)
                
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.markdown("#### Health Score")
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=health_score,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Score"},
                        gauge={
                            'axis': {'range': [None, 100]},
                            'bar': {'color': "#4ECDC4"},
                            'steps': [
                                {'range': [0, 33], 'color': "#FFE66D"},
                                {'range': [33, 66], 'color': "#95E1D3"},
                                {'range': [66, 100], 'color': "#38E54D"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 80
                            }
                        }
                    ))
                    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.markdown("#### Nutritional Balance")
                    
                    total_protein = sum(NUTRITION_DATA[item['name']]['protein'] for item in detected_items)
                    total_carbs = sum(NUTRITION_DATA[item['name']]['carbs'] for item in detected_items)
                    total_fat = sum(NUTRITION_DATA[item['name']]['fat'] for item in detected_items)
                    total_fiber = sum(NUTRITION_DATA[item['name']]['fiber'] for item in detected_items)
                    
                    st.markdown(f"**Protein:** {total_protein:.1f}g")
                    st.progress(min(total_protein / 50, 1.0))
                    
                    st.markdown(f"**Carbohydrates:** {total_carbs:.1f}g")
                    st.progress(min(total_carbs / 130, 1.0))
                    
                    st.markdown(f"**Fat:** {total_fat:.1f}g")
                    st.progress(min(total_fat / 65, 1.0))
                    
                    st.markdown(f"**Fiber:** {total_fiber:.1f}g")
                    st.progress(min(total_fiber / 25, 1.0))
                
                st.markdown("---")
                
                daily_percentage = (total_calories / daily_calorie_goal) * 100
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Daily Calorie Progress", f"{daily_percentage:.1f}%",
                             delta=f"{total_calories} / {daily_calorie_goal} kcal")
                
                with col2:
                    item_count = len(detected_items)
                    st.metric("Items Detected", item_count)
                
                with col3:
                    avg_confidence = np.mean([item['confidence'] for item in detected_items])
                    st.metric("Avg Detection Confidence", f"{avg_confidence:.1%}")
                
                st.markdown("---")
                
                st.markdown("#### 💡 Recommendations")
                
                if health_score < 50:
                    st.warning("Consider adding more fruits and vegetables to your meal for better nutritional balance.")
                elif health_score < 75:
                    st.info("Good balance! Try incorporating more fiber-rich foods for optimal nutrition.")
                else:
                    st.success("Excellent nutritional profile! Your meal contains a healthy mix of nutrients.")
                
                if total_fiber < 10:
                    st.info("💡 **Tip:** Aim for at least 25g of fiber daily for optimal digestive health.")
                
                if daily_percentage > 50:
                    st.warning("⚠️ This meal represents a significant portion of your daily calorie goal. Consider portion sizes.")
            else:
                st.info("Upload an image to see health insights and recommendations.")
        
        with tab4:
            st.markdown("### 🎯 Model Training Performance")
            st.markdown("View the training metrics and performance curves of the AI model")
            
            training_results_path = Path("fruits_vegetables_model_v1")
            
            if training_results_path.exists():
                csv_file = training_results_path / "results.csv"
                
                if csv_file.exists():
                    df_train = pd.read_csv(csv_file)
                    df_train.columns = df_train.columns.str.strip()
                    
                    # Overview metrics at the top
                    st.markdown("#### 📊 Training Overview")
                    final_metrics = df_train.iloc[-1]
                    
                    metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
                    
                    with metric_col1:
                        st.metric("Total Epochs", f"{int(df_train['epoch'].max())}")
                    with metric_col2:
                        st.metric("Best mAP@50", f"{df_train['metrics/mAP50(B)'].max():.3f}")
                    with metric_col3:
                        st.metric("Final Precision", f"{final_metrics['metrics/precision(B)']:.3f}")
                    with metric_col4:
                        st.metric("Final Recall", f"{final_metrics['metrics/recall(B)']:.3f}")
                    with metric_col5:
                        st.metric("mAP@50-95", f"{final_metrics['metrics/mAP50-95(B)']:.3f}")
                    
                    st.markdown("---")
                    st.markdown("#### 📸 Model Evaluation Curves")
                    
                    viz_col1, viz_col2 = st.columns(2)
                    
                    with viz_col1:
                        st.markdown("**F1-Confidence Curve**")
                        f1_curve_path = training_results_path / "BoxF1_curve.png"
                        if f1_curve_path.exists():
                            st.image(str(f1_curve_path), use_column_width=True)
                        else:
                            st.info("F1 curve not available")
                    
                    with viz_col2:
                        st.markdown("**Precision-Recall Curve**")
                        pr_curve_path = training_results_path / "BoxPR_curve.png"
                        if pr_curve_path.exists():
                            st.image(str(pr_curve_path), use_column_width=True)
                        else:
                            st.info("PR curve not available")
                    
                    viz_col3, viz_col4 = st.columns(2)
                    
                    with viz_col3:
                        st.markdown("**Precision-Confidence Curve**")
                        p_curve_path = training_results_path / "BoxP_curve.png"
                        if p_curve_path.exists():
                            st.image(str(p_curve_path), use_column_width=True)
                        else:
                            st.info("Precision curve not available")
                    
                    with viz_col4:
                        st.markdown("**Recall-Confidence Curve**")
                        r_curve_path = training_results_path / "BoxR_curve.png"
                        if r_curve_path.exists():
                            st.image(str(r_curve_path), use_column_width=True)
                        else:
                            st.info("Recall curve not available")
                    
                    st.markdown("---")
                    st.markdown("#### 🎯 Confusion Matrix & Results")
                    
                    viz_col5, viz_col6 = st.columns(2)
                    
                    with viz_col5:
                        st.markdown("**Normalized Confusion Matrix**")
                        confusion_matrix_path = training_results_path / "confusion_matrix_normalized.png"
                        if confusion_matrix_path.exists():
                            st.image(str(confusion_matrix_path), use_column_width=True)
                        else:
                            st.info("Confusion matrix not available")
                    
                    with viz_col6:
                        st.markdown("**Training Results Overview**")
                        results_png_path = training_results_path / "results.png"
                        if results_png_path.exists():
                            st.image(str(results_png_path), use_column_width=True)
                        else:
                            st.info("Results overview not available")
                    
                    st.markdown("---")
                    st.markdown("#### 🏷️ Data Distribution")
                    
                    labels_path = training_results_path / "labels.jpg"
                    if labels_path.exists():
                        st.image(str(labels_path), use_column_width=True, caption="Dataset Label Distribution")
                    else:
                        st.info("Label distribution not available")
                    
                    st.markdown("---")
                    st.markdown("#### 📦 Training Samples")
                    st.markdown("Sample training batches with ground truth annotations")
                    
                    train_col1, train_col2, train_col3 = st.columns(3)
                    
                    with train_col1:
                        train_batch0 = training_results_path / "train_batch0.jpg"
                        if train_batch0.exists():
                            st.image(str(train_batch0), use_column_width=True, caption="Training Batch 0")
                    
                    with train_col2:
                        train_batch1 = training_results_path / "train_batch1.jpg"
                        if train_batch1.exists():
                            st.image(str(train_batch1), use_column_width=True, caption="Training Batch 1")
                    
                    with train_col3:
                        train_batch2 = training_results_path / "train_batch2.jpg"
                        if train_batch2.exists():
                            st.image(str(train_batch2), use_column_width=True, caption="Training Batch 2")
                    
                    st.markdown("---")
                    st.markdown("#### 🔍 Validation Predictions")
                    st.markdown("Model predictions on validation set (left: ground truth, right: predictions)")
                    
                    for i in range(3):
                        val_col1, val_col2 = st.columns(2)
                        
                        with val_col1:
                            val_labels = training_results_path / f"val_batch{i}_labels.jpg"
                            if val_labels.exists():
                                st.image(str(val_labels), use_column_width=True, caption=f"Val Batch {i} - Ground Truth")
                        
                        with val_col2:
                            val_pred = training_results_path / f"val_batch{i}_pred.jpg"
                            if val_pred.exists():
                                st.image(str(val_pred), use_column_width=True, caption=f"Val Batch {i} - Predictions")
                    
                else:
                    st.warning("Training results CSV not found.")
            else:
                st.warning("Training results directory not found.")

if __name__ == "__main__":
    main()
