
// ==========================================
// HIRESPHERE AI - CINEMATIC INTRO
// ==========================================

document.addEventListener("DOMContentLoaded", function () {

    const intro = document.getElementById("hs-intro");

    if (!intro) {
        return;
    }

    // Display the opening only once per browser tab.
    const alreadyShown = sessionStorage.getItem(
        "hiresphereIntroShown"
    );

    if (alreadyShown === "true") {
        intro.remove();
        return;
    }

    sessionStorage.setItem(
        "hiresphereIntroShown",
        "true"
    );

    // Remove the intro after 3 seconds.
    setTimeout(function () {

        if (intro && intro.parentNode) {
            intro.remove();
        }

    }, 3000);

});
