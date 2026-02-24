document.addEventListener('DOMContentLoaded', function() {
    const circularScore = document.querySelector('.circular-score');
    if (circularScore) {
        const score = parseFloat(circularScore.dataset.score);
        circularScore.style.background = `conic-gradient(#4ecdc4 0% ${score}%, #333 ${score}% 100%)`;
    }
});