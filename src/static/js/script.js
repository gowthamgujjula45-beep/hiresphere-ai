
document.addEventListener("DOMContentLoaded", function () {

    // Find all forms on the current page
    const forms = document.querySelectorAll("form");

    forms.forEach(function (form) {

        form.addEventListener("submit", function (event) {

            // Stop duplicate form submissions
            if (form.dataset.submitting === "true") {
                event.preventDefault();
                return;
            }

            // Find the Generate button
            const button = form.querySelector(".analyze-btn");

            if (!button) {
                return;
            }

            // Mark the form as submitting
            form.dataset.submitting = "true";

            // Disable the button
            button.disabled = true;

            // Add loading animation
            button.classList.add("is-loading");

            // Show loading message
            button.innerHTML = `
                <span class="btn-spinner"></span>
                <span class="btn-text">Generating...</span>
            `;

        });

    });

});
