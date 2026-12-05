
from pathlib import Path
from io import BytesIO
import json
import streamlit as st
from PIL import Image

from visioncheck.generator import generate_dataset
from visioncheck.evaluator import ask_gemini, evaluate_answer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).parent
DATA = ROOT / "data"
ASSETS = ROOT / "assets"

DATASET_FILE = DATA / "dataset.json"
RESULTS_FILE = DATA / "visioncheck_results.json"

DATA.mkdir(exist_ok=True)
ASSETS.mkdir(exist_ok=True)

st.set_page_config(
    page_title="VisionCheck AI | Nova Minds",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# LOAD CSS
# --------------------------------------------------

css_file = ASSETS / "style.css"

if css_file.exists():
    st.markdown(
        f"<style>{css_file.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )
else:
    st.error("Missing assets/style.css. Please create it.")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "dataset" not in st.session_state:
    st.session_state.dataset = None

if "results" not in st.session_state:
    st.session_state.results = []

    if RESULTS_FILE.exists():
        try:
            with open(RESULTS_FILE, "r", encoding="utf-8") as file:
                saved_results = json.load(file)

            if isinstance(saved_results, list):
                st.session_state.results = saved_results

        except (json.JSONDecodeError, OSError):
            st.session_state.results = []

if "upload_result" not in st.session_state:
    st.session_state.upload_result = None

if "upload_signature" not in st.session_state:
    st.session_state.upload_signature = None

if "sample_count_changed" not in st.session_state:
    st.session_state.sample_count_changed = False

if "demo_results" not in st.session_state:
    st.session_state.demo_results = []


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def load_dataset():
    """Load the saved dataset."""

    if st.session_state.dataset is not None:
        return st.session_state.dataset

    if DATASET_FILE.exists():
        try:
            with open(DATASET_FILE, "r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, list):
                st.session_state.dataset = data
                return data

        except (json.JSONDecodeError, OSError) as error:
            st.error(f"Could not load dataset: {error}")

    return []


def get_image_path(record):
    """Find the image belonging to a dataset record."""

    image_name = record.get("image")

    if not image_name:
        return None

    image_path = Path(image_name)

    if not image_path.is_absolute():
        image_path = DATA / image_path

    if image_path.exists():
        return image_path

    return None


def check_answer(prediction, reference):
    """Handle boolean or dictionary evaluation responses."""

    evaluation = evaluate_answer(prediction, reference)

    if isinstance(evaluation, dict):
        return bool(
            evaluation.get(
                "correct",
                evaluation.get("is_correct", False)
            )
        )

    if isinstance(evaluation, (tuple, list)) and evaluation:
        return bool(evaluation[0])

    return bool(evaluation)


def save_results():
    """Save live Gemini evaluation results to JSON."""

    try:
        with open(RESULTS_FILE, "w", encoding="utf-8") as file:
            json.dump(
                st.session_state.results,
                file,
                indent=4,
                ensure_ascii=False
            )

        return True

    except OSError as error:
        st.error(f"Could not save evaluation results: {error}")
        return False


def clear_results():
    """Clear old results when a new dataset is generated."""

    st.session_state.results = []
    st.session_state.demo_results = []
    save_results()


def mark_sample_count_changed():
    """Remember that the sample-count slider changed."""

    st.session_state.sample_count_changed = True


def update_result(new_result):
    """Add or replace a live Gemini result without duplicates."""

    results = st.session_state.results

    for index, old_result in enumerate(results):

        same_task = (
            str(old_result.get("sample"))
            == str(new_result.get("sample"))
            and
            str(old_result.get("task"))
            == str(new_result.get("task"))
        )

        if same_task:
            results[index] = new_result
            save_results()
            return

    results.append(new_result)
    save_results()


def is_quota_error(error_message):
    """Identify Gemini quota and rate-limit errors."""

    message = error_message.upper()

    return (
        "429" in message
        or "RESOURCE_EXHAUSTED" in message
    )


def run_offline_demo(dataset, max_tasks=5):
    """
    Run an illustrative offline demonstration.

    These are scripted responses, not real Gemini predictions.
    Demo results are kept separate from live evaluation results.
    """

    demo_results = []
    task_index = 0

    for record in dataset:

        for task in record.get("tasks", []):

            if task_index >= max_tasks:
                return demo_results

            reference = str(task.get("answer", ""))

            # Four illustrative matching responses and one
            # intentionally incorrect response.
            if task_index % 5 == 4:
                prediction = "DEMO_WRONG_RESPONSE"
            else:
                prediction = reference

            is_correct = check_answer(prediction, reference)

            demo_results.append({
                "sample": record.get("id", ""),
                "task": task.get("id", ""),
                "type": task.get("type", ""),
                "question": task.get("question", ""),
                "reference": reference,
                "prediction": prediction,
                "correct": is_correct,
                "error": None
            })

            task_index += 1

    return demo_results


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    brand_col1, brand_col2 = st.columns(
        [1, 2.8],
        vertical_alignment="center"
    )

    with brand_col1:

        logo_file = ASSETS / "nova_minds_logo.webp"

        if logo_file.exists():
            st.image(str(logo_file), width=72)
        else:
            st.markdown(
                '<div class="brand-logo-fallback">NM</div>',
                unsafe_allow_html=True
            )

    with brand_col2:

        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="brand-name">VisionCheck <span>AI</span></div>
                <div class="brand-caption">NOVA MINDS</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    st.markdown("#### WORKSPACE")

    page = st.radio(
        "Navigation",
        ["Overview", "Dataset", "Image Upload", "Evaluation"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("#### MODEL SETTINGS")

    model = st.selectbox(
        "Gemini model",
        [
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash"
        ],
        index=0
    )

    sample_count = st.slider(
        "Number of samples",
        min_value=5,
        max_value=50,
        value=15,
        step=5,
        on_change=mark_sample_count_changed
    )

    st.markdown("---")

    st.markdown(
        """
        <div class="sidebar-status">
            <span class="status-dot"></span>
            All systems ready
        </div>
        <div class="sidebar-footer">
            VISIONCHECK AI · 2026<br>
            Built by Team Nova Minds
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# AUTOMATIC DATASET UPDATE
# --------------------------------------------------

if st.session_state.sample_count_changed:

    st.session_state.sample_count_changed = False

    try:

        with st.spinner(
            f"Updating dataset to {sample_count} samples..."
        ):

            generated = generate_dataset(
                sample_count,
                DATA,
                seed=42
            )

            if isinstance(generated, list):
                st.session_state.dataset = generated
            else:
                st.session_state.dataset = None

            updated_dataset = load_dataset()

            if updated_dataset and len(updated_dataset) == sample_count:

                clear_results()

                st.success(
                    f"Dataset automatically updated to "
                    f"{len(updated_dataset)} samples."
                )

            elif updated_dataset:

                st.warning(
                    f"The generator created {len(updated_dataset)} samples, "
                    f"but {sample_count} were requested."
                )

            else:

                st.error(
                    "Dataset update failed. Please check generator.py."
                )

    except Exception as error:
        st.error(f"Automatic dataset update failed: {error}")


# --------------------------------------------------
# LOAD DATA AND METRICS
# --------------------------------------------------

dataset = load_dataset()

total_samples = len(dataset)

total_tasks = sum(
    len(record.get("tasks", []))
    for record in dataset
)

# Only live Gemini results are counted here.
total_evaluated = sum(
    1 for result in st.session_state.results
    if not result.get("error")
)

correct_answers = sum(
    1 for result in st.session_state.results
    if result.get("correct", False)
    and not result.get("error")
)

accuracy = (
    correct_answers / total_evaluated * 100
    if total_evaluated else 0
)


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="topbar">
        <div>
            <div class="eyebrow">NOVA MINDS / AI WORKSPACE</div>
            <div class="topbar-title">VisionCheck AI</div>
        </div>
        <div class="topbar-status">
            <span class="status-dot"></span>
            System online
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# OVERVIEW PAGE
# --------------------------------------------------

if page == "Overview":

    st.markdown(
        """
        <div class="welcome-section">
            <div class="welcome-label">VISUAL INTELLIGENCE PLATFORM</div>
            <h1>See more. Understand better.</h1>
            <p>
                Generate synthetic retail shelf images and evaluate
                AI visual reasoning with Gemini.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Workspace overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        (c1, "Dataset samples", total_samples, "images", "▧"),
        (c2, "Evaluation tasks", total_tasks, "questions", "◈"),
        (c3, "Correct answers", correct_answers, "matches", "✓"),
        (c4, "Accuracy", f"{accuracy:.1f}%", "live exact match", "◎")
    ]

    for column, label, value, caption, symbol in metrics:

        with column:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-top">
                        <span>{label}</span>
                        <span class="metric-symbol">{symbol}</span>
                    </div>
                    <div class="metric-number">{value}</div>
                    <div class="metric-caption">{caption}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div class="section-title">Get started</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    with a:

        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon purple-icon">▧</div>
                <h3>Dataset generation</h3>
                <p>
                    Create synthetic retail shelf images with
                    product counting, empty-row and misplaced-product tasks.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Generate dataset",
            key="overview_generate",
            use_container_width=True
        ):

            try:

                with st.spinner("Generating your dataset..."):

                    generated = generate_dataset(
                        sample_count,
                        DATA,
                        seed=42
                    )

                    if isinstance(generated, list):
                        st.session_state.dataset = generated
                    else:
                        st.session_state.dataset = None

                    current_dataset = load_dataset()

                    if current_dataset:

                        clear_results()

                        st.success("Dataset generated successfully.")
                        st.rerun()

                    else:
                        st.warning("No dataset was generated.")

            except Exception as error:
                st.error(f"Dataset generation failed: {error}")

    with b:

        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon cyan-icon">◈</div>
                <h3>AI model evaluation</h3>
                <p>
                    Run Gemini on generated visual tasks and compare
                    its answers with the reference answers.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "Open evaluation",
            key="overview_evaluate",
            use_container_width=True
        ):
            st.session_state.open_evaluation = True
            st.rerun()

    with c:

        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon teal-icon">⬆</div>
                <h3>Upload shelf image</h3>
                <p>
                    Upload your own retail shelf photo and ask Gemini
                    to identify products or answer visual questions.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            "Select Image Upload from the sidebar to begin."
        )

    st.markdown(
        '<div class="section-title">Recent workspace activity</div>',
        unsafe_allow_html=True
    )

    if dataset:

        st.markdown(
            f"""
            <div class="activity-row">
                <div class="activity-icon">✓</div>
                <div>
                    <strong>Dataset available</strong>
                    <p>
                        {total_samples} visual samples are ready
                        in your workspace.
                    </p>
                </div>
                <span class="activity-badge">Ready</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            """
            <div class="empty-card">
                <div class="empty-symbol">▧</div>
                <h3>Your workspace is ready</h3>
                <p>Generate a dataset to begin your visual evaluation.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    if st.session_state.results:

        st.markdown(
            f"""
            <div class="activity-row">
                <div class="activity-icon">✓</div>
                <div>
                    <strong>Live evaluation activity</strong>
                    <p>
                        {total_evaluated} successful live task results with
                        {accuracy:.1f}% accuracy.
                    </p>
                </div>
                <span class="activity-badge">Saved</span>
            </div>
            """,
            unsafe_allow_html=True
        )


# --------------------------------------------------
# DATASET PAGE
# --------------------------------------------------

elif page == "Dataset":

    st.markdown(
        """
        <div class="page-intro">
            <div class="eyebrow">WORKSPACE / DATASET</div>
            <h1>Dataset library</h1>
            <p>
                Explore your generated retail shelf images and their tasks.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    left, right = st.columns([3, 1])

    with left:
        st.markdown(f"**{total_samples} samples available**")

    with right:

        if st.button(
            "＋ Generate new dataset",
            use_container_width=True
        ):

            try:

                with st.spinner("Generating dataset..."):

                    generated = generate_dataset(
                        sample_count,
                        DATA,
                        seed=42
                    )

                    if isinstance(generated, list):
                        st.session_state.dataset = generated
                    else:
                        st.session_state.dataset = None

                    current_dataset = load_dataset()

                    if current_dataset:

                        clear_results()

                        st.success("New dataset generated.")
                        st.rerun()

                    else:
                        st.warning("No dataset was generated.")

            except Exception as error:
                st.error(f"Generation failed: {error}")

    dataset = load_dataset()

    if dataset:

        for index, record in enumerate(dataset):

            image_path = get_image_path(record)
            tasks = record.get("tasks", [])

            with st.container(border=True):

                image_col, details_col = st.columns([1, 2])

                with image_col:

                    if image_path:

                        st.image(
                            str(image_path),
                            use_container_width=True
                        )

                    else:
                        st.warning("Image not found.")

                with details_col:

                    st.markdown(f"### Sample {index + 1:02d}")

                    st.caption(
                        f"Sample ID: {record.get('id', index + 1)}"
                    )

                    st.write(f"**Tasks:** {len(tasks)}")

                    for task in tasks:

                        with st.expander(
                            task.get(
                                "type",
                                "Task"
                            ).replace("_", " ").title()
                        ):

                            st.write(task.get("question", ""))

                            st.markdown("**Reference answer**")
                            st.write(task.get("answer", ""))

    else:

        st.markdown(
            """
            <div class="empty-card">
                <div class="empty-symbol">▧</div>
                <h3>No dataset found</h3>
                <p>
                    Generate your first dataset to see your visual samples here.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )


# --------------------------------------------------
# IMAGE UPLOAD PAGE
# --------------------------------------------------

elif page == "Image Upload":

    st.markdown(
        """
        <div class="page-intro">
            <div class="eyebrow">WORKSPACE / IMAGE ANALYSIS</div>
            <h1>Upload a shelf image</h1>
            <p>
                Choose your own retail shelf photo and ask Gemini to analyse it.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.info(
        "This is a separate image-analysis feature. "
        "Its responses are not included in the dataset benchmark accuracy."
    )

    uploaded_file = st.file_uploader(
        "Choose a shelf image",
        type=["png", "jpg", "jpeg", "webp"],
        help="Upload a PNG, JPG, JPEG or WEBP image."
    )

    if uploaded_file is not None:

        file_signature = (
            uploaded_file.name,
            uploaded_file.size
        )

        if st.session_state.upload_signature != file_signature:

            st.session_state.upload_signature = file_signature
            st.session_state.upload_result = None

        image_col, question_col = st.columns([1, 1])

        with image_col:

            st.markdown("**Uploaded image**")

            st.image(
                uploaded_file,
                caption=uploaded_file.name,
                use_container_width=True
            )

        with question_col:

            st.markdown("**Ask Gemini about this image**")

            upload_question = st.text_area(
                "Your question",
                value=(
                    "Identify the products visible on this retail shelf. "
                    "Count the products where possible and describe "
                    "anything unusual, such as empty spaces or misplaced items."
                ),
                height=160,
                key="upload_question"
            )

            if st.button(
                "Analyse image with Gemini",
                type="primary",
                use_container_width=True,
                disabled=not upload_question.strip()
            ):

                try:

                    upload_dir = DATA / "uploads"
                    upload_dir.mkdir(parents=True, exist_ok=True)

                    image_path = (
                        upload_dir / "uploaded_shelf_image.png"
                    )

                    image = Image.open(
                        BytesIO(uploaded_file.getvalue())
                    ).convert("RGB")

                    image.save(image_path, format="PNG")

                    with st.spinner(
                        "Gemini is analysing your image..."
                    ):

                        response = ask_gemini(
                            image_path,
                            upload_question.strip(),
                            model
                        )

                    st.session_state.upload_result = response

                except Exception as error:

                    st.session_state.upload_result = None

                    if is_quota_error(str(error)):

                        st.error(
                            "Gemini API quota or rate limit reached. "
                            "Please try again after the quota resets."
                        )

                    else:

                        st.error(
                            f"Image analysis failed: {error}"
                        )

        if st.session_state.upload_result:

            st.markdown(
                '<div class="section-title">Gemini analysis</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                st.session_state.upload_result
            )

    else:

        st.markdown(
            """
            <div class="empty-card">
                <div class="empty-symbol">⬆</div>
                <h3>No image uploaded yet</h3>
                <p>
                    Choose a shelf image above to begin analysing it with Gemini.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )


# --------------------------------------------------
# EVALUATION PAGE
# --------------------------------------------------

elif page == "Evaluation":

    st.markdown(
        """
        <div class="page-intro">
            <div class="eyebrow">WORKSPACE / MODEL EVALUATION</div>
            <h1>Model evaluation</h1>
            <p>
                Measure Gemini's ability to understand retail shelf images.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    dataset = load_dataset()

    total_samples = len(dataset)

    total_tasks = sum(
        len(record.get("tasks", []))
        for record in dataset
    )

    st.markdown(
        f"""
        <div class="evaluation-info">
            <div>
                <span class="info-label">SELECTED MODEL</span>
                <strong>{model}</strong>
            </div>
            <div>
                <span class="info-label">AVAILABLE IMAGES</span>
                <strong>{total_samples}</strong>
            </div>
            <div>
                <span class="info-label">TOTAL TASKS</span>
                <strong>{total_tasks}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if not dataset:

        st.warning(
            "Please generate a dataset before starting evaluation."
        )

    else:

        # --------------------------------------------------
        # OFFLINE DEMO
        # --------------------------------------------------

        st.markdown("### Offline demonstration")

        st.info(
            "Try the evaluation workflow without using the Gemini API. "
            "These are illustrative sample predictions, not real AI results."
        )

        if st.button(
            "Run offline demo",
            use_container_width=True,
            key="run_offline_demo"
        ):

            st.session_state.demo_results = run_offline_demo(
                dataset,
                max_tasks=5
            )

            st.success("Offline demonstration completed.")

        if st.session_state.results:

            st.info(
                "Previously completed live Gemini results are loaded automatically. "
                "Starting evaluation will continue with unfinished tasks."
            )

        if st.button(
            "Start / Resume Gemini evaluation",
            type="primary",
            use_container_width=True
        ):

            all_tasks = []

            for record in dataset:

                for task in record.get("tasks", []):

                    all_tasks.append((record, task))

            completed = set()

            for item in st.session_state.results:

                if not item.get("error"):

                    completed.add(
                        (
                            str(item.get("sample")),
                            str(item.get("task"))
                        )
                    )

            pending_tasks = [

                (record, task)

                for record, task in all_tasks

                if (
                    str(record.get("id")),
                    str(task.get("id"))
                ) not in completed

            ]

            if not pending_tasks:

                st.success(
                    "All evaluation tasks have successful saved results."
                )

            else:

                progress = st.progress(0)
                status = st.empty()

                total_pending = len(pending_tasks)

                for index, (record, task) in enumerate(pending_tasks):

                    image_path = get_image_path(record)

                    question = task.get("question", "")
                    reference = task.get("answer", "")

                    status.write(
                        f"Evaluating task {index + 1} "
                        f"of {total_pending}..."
                    )

                    try:

                        if image_path is None:

                            raise FileNotFoundError(
                                f"Image not found for sample "
                                f"{record.get('id')}"
                            )

                        prediction = ask_gemini(
                            image_path,
                            question,
                            model
                        )

                        is_correct = check_answer(
                            prediction,
                            reference
                        )

                        result = {
                            "sample": record.get("id", index + 1),
                            "task": task.get("id", ""),
                            "type": task.get("type", ""),
                            "question": question,
                            "reference": reference,
                            "prediction": prediction,
                            "correct": is_correct,
                            "error": None
                        }

                        update_result(result)

                    except Exception as error:

                        error_message = str(error)

                        if is_quota_error(error_message):

                            status.error(
                                "Gemini API quota or rate limit reached. "
                                "Completed results have been saved. "
                                "You can resume later."
                            )

                            break

                        result = {
                            "sample": record.get("id", index + 1),
                            "task": task.get("id", ""),
                            "type": task.get("type", ""),
                            "question": question,
                            "reference": reference,
                            "prediction": "",
                            "correct": False,
                            "error": error_message
                        }

                        update_result(result)

                    progress.progress(
                        (index + 1) / total_pending
                    )

                else:

                    status.success(
                        "Evaluation completed successfully."
                    )

                st.rerun()

    # --------------------------------------------------
    # DISPLAY OFFLINE DEMO RESULTS
    # --------------------------------------------------

    if st.session_state.demo_results:

        demo_results = st.session_state.demo_results

        st.markdown("## Offline demo results")

        st.warning(
            "DEMO ONLY — These predictions are illustrative. "
            "They are not generated by Gemini and are not benchmark results."
        )

        demo_total = len(demo_results)

        demo_correct = sum(
            1 for item in demo_results
            if item.get("correct", False)
        )

        demo_incorrect = demo_total - demo_correct

        demo_accuracy = (
            demo_correct / demo_total * 100
            if demo_total else 0
        )

        d1, d2, d3 = st.columns(3)

        d1.metric("Demo tasks", demo_total)
        d2.metric("Illustrative matches", demo_correct)
        d3.metric("Demo match rate", f"{demo_accuracy:.1f}%")

        st.caption(
            f"Illustrative incorrect responses: {demo_incorrect}"
        )

        for item in demo_results:

            status_text = (
                "Correct" if item["correct"] else "Incorrect"
            )

            symbol = "✓" if item["correct"] else "×"

            with st.expander(
                f"{symbol} Sample {item['sample']} · "
                f"{item['type']} · {status_text}"
            ):

                st.markdown("**Question**")
                st.write(item["question"])

                st.markdown("**Reference answer**")
                st.write(item["reference"])

                st.markdown("**Illustrative demo prediction**")
                st.write(item["prediction"])

    # --------------------------------------------------
    # DISPLAY SAVED LIVE GEMINI RESULTS
    # --------------------------------------------------

    results = st.session_state.results

    if results:

        st.markdown(
            '<div class="section-title">Live Gemini evaluation results</div>',
            unsafe_allow_html=True
        )

        successful_results = [
            item for item in results
            if not item.get("error")
        ]

        evaluated = len(successful_results)

        correct = sum(
            1 for item in successful_results
            if item.get("correct", False)
        )

        errors = sum(
            1 for item in results
            if item.get("error")
        )

        incorrect = sum(
            1 for item in successful_results
            if not item.get("correct", False)
        )

        result_accuracy = (
            correct / evaluated * 100
            if evaluated else 0
        )

        r1, r2, r3 = st.columns(3)

        r1.metric("Successful live tasks", evaluated)
        r2.metric("Correct answers", correct)
        r3.metric("Live exact-match accuracy", f"{result_accuracy:.1f}%")

        st.caption(
            f"Incorrect: {incorrect} · API or processing errors: {errors}"
        )

        for item in results:

            if item.get("error"):

                status_text = "Error"
                icon = "⚠️"

            elif item.get("correct"):

                status_text = "Correct"
                icon = "✓"

            else:

                status_text = "Incorrect"
                icon = "×"

            with st.expander(
                f"{icon} Sample {item.get('sample')} · "
                f"{item.get('type', 'Task')} · {status_text}"
            ):

                st.markdown("**Question**")
                st.write(item.get("question", ""))

                st.markdown("**Reference answer**")
                st.write(item.get("reference", ""))

                st.markdown("**Gemini response**")
                st.write(
                    item.get("prediction") or "No response"
                )

                if item.get("error"):
                    st.error(item["error"])

        json_data = json.dumps(
            results,
            indent=4,
            ensure_ascii=False
        )

        st.download_button(
            "Download live evaluation results",
            data=json_data,
            file_name="visioncheck_results.json",
            mime="application/json",
            use_container_width=True
        )

        st.caption(
            "Saved locally at: data/visioncheck_results.json"
        )

    else:

        st.info(
            "No live Gemini evaluation results have been saved yet. "
            "You can try Offline Demo Mode without using the API."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="main-footer">
        <div class="footer-brand">
            VisionCheck <span>AI</span>
        </div>
        <p>Intelligent vision. Reliable evaluation.</p>
        <div class="footer-copy">TEAM NOVA MINDS · 2026</div>
    </div>
    """,
    unsafe_allow_html=True
)
