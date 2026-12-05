"""Minimal EN/AR UI translations. Dataset values and backend field values stay in English."""
from __future__ import annotations

T: dict[str, dict[str, str]] = {
    "en": {
        "app_name": "AqarVision", "tagline": "AI Real Estate Valuation & Advisory",
        "nav_dashboard": "Dashboard", "nav_predictor": "Price Predictor", "nav_chat": "AI Assistant",
        "nav_vision": "Image Analyzer", "nav_explorer": "Market Explorer", "nav_report": "Valuation Report",
        "language": "Language", "backend_url": "Backend URL", "api_online": "API online",
        "api_offline": "API offline", "retry": "Re-check", "loading": "Loading…",
        "welcome": "Welcome to AqarVision",
        "welcome_sub": "Value Egyptian properties, explore the market, chat with the AI advisor and analyze interiors — in one place.",
        "system_status": "System status", "listings": "Listings in dataset", "compound_benchmarks": "Compound benchmarks",
        "city_benchmarks": "City-level benchmark rows", "cities": "Cities", "median_price": "Median listing price",
        "median_ppsqm": "Median price / m²", "market_insights": "Market insights (from project datasets)",
        "quick_access": "Quick access", "open": "Open", "listings_by_city": "Listings by city",
        "median_ppsqm_by_city": "Median price per m² by city", "deal_tiers": "Deal tier distribution",
        "top_compounds": "Compounds by median price per m²",
        "predict_title": "Property Price Predictor", "predict_sub": "Estimate a fair market price using the XGBoost model.",
        "type": "Property type", "governorate": "Governorate", "city": "City", "district": "District",
        "compound": "Compound", "area": "Area (m²)", "bedrooms": "Bedrooms", "bathrooms": "Bathrooms",
        "maid_room": "Maid room", "finishing": "Finishing status", "pool": "Pool", "garden": "Garden",
        "sea_view": "Sea view", "payment": "Payment method", "predict_btn": "Estimate price",
        "predicting": "Calculating estimate…", "predicted_price": "Predicted price", "price_range": "Estimated range",
        "min_price": "Minimum", "max_price": "Maximum", "price_sqm": "Price per m²", "model_used": "Model",
        "range_note": "Range is the model's empirical 80% interval on its hold-out test set.",
        "go_report": "Create valuation report", "no_prediction": "No prediction yet. Fill in the form and press “Estimate price”.",
        "chat_title": "AI Real Estate Assistant", "chat_sub": "Ask in Arabic or English about listings, prices and compounds.",
        "chat_placeholder": "Ask about properties, prices, compounds…", "clear_chat": "Clear conversation",
        "suggested": "Suggested questions", "session": "Session", "thinking": "Searching the data…",
        "chat_note": "Each question is answered independently — the backend does not use earlier messages as context.",
        "chat_empty": "Start the conversation with a question or pick a suggestion.",
        "vision_title": "Interior Image Analyzer", "vision_sub": "Classify room type and interior style.",
        "upload": "Upload a room photo (JPG, JPEG, PNG, WEBP · max 5 MB)", "analyze": "Analyze image",
        "analyzing": "Analyzing image…", "room_type": "Room type", "style": "Interior style",
        "confidence": "Overall confidence", "low_conf": "Low confidence — the model is unsure about this image.",
        "vision_empty": "Upload an image to see predictions.", "room_probs": "Room type probabilities",
        "style_probs": "Style probabilities",
        "explorer_title": "Market Explorer", "explorer_sub": "Explore the project's listings and compound benchmarks.",
        "tab_listings": "Listings", "tab_cities": "Cities", "tab_types": "Property types", "tab_prices": "Price distribution",
        "tab_compounds": "Compounds & developers", "tab_payment": "Payment plans",
        "search": "Search title, compound, developer, district", "no_results": "No listings match the current filters.",
        "report_title": "Property Valuation Report", "report_sub": "Download a PDF summary of your latest estimate.",
        "download_pdf": "Download PDF report", "report_empty": "Run a price prediction first — the report is built from it.",
        "client_name": "Prepared for (optional)", "property_ref": "Property reference (optional)",
        "disclaimer_short": "Estimates only — not a formal appraisal.",
    },
    "ar": {
        "app_name": "عقار فيجن", "tagline": "تقييم واستشارات عقارية بالذكاء الاصطناعي",
        "nav_dashboard": "لوحة التحكم", "nav_predictor": "تقدير السعر", "nav_chat": "المساعد الذكي",
        "nav_vision": "تحليل الصور", "nav_explorer": "مستكشف السوق", "nav_report": "تقرير التقييم",
        "language": "اللغة", "backend_url": "عنوان الخادم", "api_online": "الخادم متصل",
        "api_offline": "الخادم غير متصل", "retry": "إعادة الفحص", "loading": "جارٍ التحميل…",
        "welcome": "مرحباً بك في عقار فيجن",
        "welcome_sub": "قيّم العقارات المصرية، واستكشف السوق، وتحدث مع المستشار الذكي، وحلل الصور الداخلية في مكان واحد.",
        "system_status": "حالة النظام", "listings": "عدد الإعلانات في البيانات", "compound_benchmarks": "مؤشرات الكمبوندات",
        "city_benchmarks": "مؤشرات على مستوى المدينة", "cities": "المدن", "median_price": "الوسيط لسعر الإعلان",
        "median_ppsqm": "الوسيط لسعر المتر", "market_insights": "مؤشرات السوق (من بيانات المشروع)",
        "quick_access": "وصول سريع", "open": "فتح", "listings_by_city": "الإعلانات حسب المدينة",
        "median_ppsqm_by_city": "الوسيط لسعر المتر حسب المدينة", "deal_tiers": "توزيع تصنيف الصفقات",
        "top_compounds": "الكمبوندات حسب الوسيط لسعر المتر",
        "predict_title": "تقدير سعر العقار", "predict_sub": "احصل على تقدير للسعر العادل باستخدام نموذج XGBoost.",
        "type": "نوع العقار", "governorate": "المحافظة", "city": "المدينة", "district": "الحي",
        "compound": "الكمبوند", "area": "المساحة (م²)", "bedrooms": "غرف النوم", "bathrooms": "الحمامات",
        "maid_room": "غرفة خادمة", "finishing": "حالة التشطيب", "pool": "حمام سباحة", "garden": "حديقة",
        "sea_view": "إطلالة بحرية", "payment": "طريقة الدفع", "predict_btn": "قدّر السعر",
        "predicting": "جارٍ حساب التقدير…", "predicted_price": "السعر المتوقع", "price_range": "النطاق المقدّر",
        "min_price": "الأدنى", "max_price": "الأعلى", "price_sqm": "سعر المتر", "model_used": "النموذج",
        "range_note": "النطاق هو فترة 80٪ تجريبية للنموذج على بيانات الاختبار.",
        "go_report": "إنشاء تقرير التقييم", "no_prediction": "لا يوجد تقدير بعد. املأ النموذج واضغط «قدّر السعر».",
        "chat_title": "مساعد العقارات الذكي", "chat_sub": "اسأل بالعربية أو الإنجليزية عن الإعلانات والأسعار والكمبوندات.",
        "chat_placeholder": "اسأل عن العقارات والأسعار والكمبوندات…", "clear_chat": "مسح المحادثة",
        "suggested": "أسئلة مقترحة", "session": "الجلسة", "thinking": "جارٍ البحث في البيانات…",
        "chat_note": "كل سؤال يُجاب بشكل مستقل — الخادم لا يستخدم الرسائل السابقة كسياق.",
        "chat_empty": "ابدأ المحادثة بسؤال أو اختر اقتراحاً.",
        "vision_title": "تحليل صور التصميم الداخلي", "vision_sub": "تصنيف نوع الغرفة والطراز.",
        "upload": "ارفع صورة غرفة (JPG, JPEG, PNG, WEBP · حتى 5 ميجابايت)", "analyze": "حلّل الصورة",
        "analyzing": "جارٍ تحليل الصورة…", "room_type": "نوع الغرفة", "style": "طراز التصميم",
        "confidence": "الثقة الإجمالية", "low_conf": "ثقة منخفضة — النموذج غير متأكد من هذه الصورة.",
        "vision_empty": "ارفع صورة لعرض النتائج.", "room_probs": "احتمالات نوع الغرفة",
        "style_probs": "احتمالات الطراز",
        "explorer_title": "مستكشف السوق", "explorer_sub": "استكشف إعلانات المشروع ومؤشرات الكمبوندات.",
        "tab_listings": "الإعلانات", "tab_cities": "المدن", "tab_types": "أنواع العقارات", "tab_prices": "توزيع الأسعار",
        "tab_compounds": "الكمبوندات والمطورون", "tab_payment": "خطط الدفع",
        "search": "ابحث بالعنوان أو الكمبوند أو المطور أو الحي", "no_results": "لا توجد إعلانات تطابق عوامل التصفية.",
        "report_title": "تقرير تقييم العقار", "report_sub": "حمّل ملخصاً بصيغة PDF لآخر تقدير.",
        "download_pdf": "تحميل تقرير PDF", "report_empty": "قم بتقدير السعر أولاً — يُبنى التقرير منه.",
        "client_name": "مُعدّ لـ (اختياري)", "property_ref": "مرجع العقار (اختياري)",
        "disclaimer_short": "تقديرات فقط — وليست تقييماً رسمياً.",
    },
}

SUGGESTED_QUESTIONS = {
    "en": ["What is the average price per sqm in New Cairo?",
           "Find a 3 bedroom apartment in Madinaty",
           "Compare developers by price per sqm",
           "Show villas in Sheikh Zayed"],
    "ar": ["عايز شقة 3 غرف في مدينتي تحت 6 مليون",
           "متوسط سعر المتر في التجمع",
           "عايز فيلا في الشيخ زايد",
           "مقارنة المطورين حسب سعر المتر"],
}


def get_lang() -> str:
    try:
        import streamlit as st
        return st.session_state.get("lang", "en")
    except Exception:
        return "en"


def t(key: str) -> str:
    lang = get_lang()
    return T.get(lang, T["en"]).get(key) or T["en"].get(key) or key


def is_rtl() -> bool:
    return get_lang() == "ar"
