const token=document.querySelector('meta[name="csrf-token"]')?.content;
document.querySelectorAll('form[method="post"],form:not([method])').forEach(form=>{if(token&&!form.querySelector('[name="_csrf_token"]')){const input=document.createElement('input');input.type='hidden';input.name='_csrf_token';input.value=token;form.appendChild(input)}});
const toggle=document.querySelector('.nav-toggle'),nav=document.querySelector('#main-navigation');
toggle?.addEventListener('click',()=>{const open=nav.classList.toggle('open');toggle.setAttribute('aria-expanded',String(open))});
document.querySelectorAll('form').forEach(form=>form.addEventListener('submit',()=>{const button=form.querySelector('button[type="submit"],button:not([type])');if(button&&!form.querySelector('[type="file"]')?.files?.length){button.dataset.label=button.textContent;button.textContent='Working…';button.disabled=true}}));
